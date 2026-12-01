"""Búsqueda reproducible de hiperparámetros y validación de candidatos."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
import json
import multiprocessing
from operator import attrgetter
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import optuna
from numba import set_num_threads

from .ambientes.coches import Coches
from .entrenamiento_curriculo import ETAPAS, Etapa, evaluar_curriculo
from .entrenamiento_heats import (
    MAX_PASOS_HEAT, SEMILLAS_REOXLAB, evaluar_poblacion_heats, sembrar_poblacion,
)
from .entrenar import entrenar
from .evolucion import siguiente_generacion
from .hiperparametros import Hiperparametros
from .registro_pistas import pista_por_nombre

SEMILLAS_ESTUDIO = (42, 7)
TRIALS_POR_FASE = {1: 24, 2: 12}
PASOS_SCREENING = 1500
BASELINE_V4 = {
    "pista": "monaco",
    "mejor_aptitud": 3466.4256624658838,
    "genomas_con_vuelta": 61,
    "total_genomas": 200,
    "finalistas_corto_10_vueltas": 4,
}


def _sugerir(trial: optuna.Trial, fase: int, base: Hiperparametros, piloto: bool) -> Hiperparametros:
    """Construye la configuración del trial con los dominios de su fase.

    Base aporta los campos fijos. En el piloto de fase 2 se fijan los pasos
    y el tamaño del heat. Se acota sigma_fin después del muestreo para
    mantener la misma distribución de Optuna en todos los trials.
    """
    config = {}
    for seccion in fields(base):
        grupo = getattr(base, seccion.name)
        valores = {}
        for campo in fields(grupo):
            nombre = campo.name
            if campo.metadata.get("fase") != fase:
                continue
            if piloto and nombre in {"tam_heat", "max_pasos"}:
                continue
            dominio = campo.metadata["optuna"]
            ui = campo.metadata["ui"]
            if campo.metadata["opciones"]:
                valores[nombre] = trial.suggest_categorical(nombre, [v for v in dominio if v in ui])
                continue
            minimo, maximo = max(dominio[0], ui[0]), min(dominio[1], ui[1])
            if type(dominio[0]) is int:
                valores[nombre] = trial.suggest_int(nombre, minimo, maximo)
            else:
                valores[nombre] = trial.suggest_float(nombre, minimo, maximo)
        if "sigma_fin" in valores:
            valores["sigma_fin"] = min(valores["sigma_fin"], valores["sigma_ini"])
        config[seccion.name] = replace(grupo, **valores)
    return replace(base, **config)


def _screening(config: Hiperparametros, semilla: int) -> dict:
    """Entrena en Mónaco con flota y mide el mejor genoma en Spa y Suzuka.

    Config contiene las opciones evolutivas y del auto. Semilla gobierna
    evolución, episodios y clima. Se devuelve la aptitud en Mónaco, las
    fracciones de vuelta recorridas en las otras pistas y el objetivo.
    """
    ajustes = config.a_kwargs_coches()
    monaco = Coches(pista=pista_por_nombre("monaco"), clave_clima="monaco",
                   semilla_clima=semilla, max_pasos=PASOS_SCREENING, **ajustes)
    resultado = entrenar(monaco, config.a_config_evolucion(), config.sesion.generaciones,
                         semilla, usar_flota=True, verbose=False)
    genoma = np.asarray(resultado["mejor_genoma"])
    progreso = {}
    for pista in ("spa", "suzuka"):
        circuito = pista_por_nombre(pista)
        coche = Coches(pista=circuito, clave_clima=circuito.clave_pista,
                       semilla_clima=semilla, max_pasos=PASOS_SCREENING, **ajustes)
        episodio = coche.ejecutar_episodio(genoma, seed=semilla)
        progreso[pista] = episodio["telemetria"]["progreso"]
    aptitud = resultado["mejor_aptitud"]
    return {"semilla": semilla, "mejor_aptitud_monaco": aptitud, "progreso": progreso,
            "objetivo": aptitud + 250.0 * (progreso["spa"] + progreso["suzuka"]) / 2.0}


def _sembrar(config: Hiperparametros, rng: np.random.Generator, ruta: Path) -> np.ndarray:
    """Siembra la población del estudio con los genomas v4 de ruta y sus mutantes.

    Conserva el orden de publicación de los padres. Alterna padres y mutantes
    al recortar una población de menos de 200. Para anchos menores se conservan
    las primeras h neuronas junto con sus pesos y sesgos correspondientes.
    """
    sembrada = sembrar_poblacion(ruta, rng)
    padres, mutantes = np.split(sembrada, 2)
    cantidad = config.engine.tam_poblacion
    poblacion = sembrada if cantidad == len(sembrada) else np.stack(
        (padres, mutantes), axis=1,
    ).reshape(sembrada.shape)[:cantidad]
    h = config.engine.n_oculta
    ancho_v4 = 6
    bloque = poblacion.shape[1] - (ancho_v4 + 1) * 2
    entradas = poblacion[:, :bloque].reshape(len(poblacion), -1, ancho_v4)[:, :, :h]
    salida = poblacion[:, bloque:-2].reshape(len(poblacion), ancho_v4, 2)[:, :h, :]
    return np.concatenate((entradas.reshape(len(poblacion), -1),
                           salida.reshape(len(poblacion), -1), poblacion[:, -2:]), axis=1)


def _correr_etapas(
    config: Hiperparametros, semilla: int, etapas: tuple[Etapa, ...], ruta: Path,
) -> tuple[np.ndarray, float, list[dict]]:
    """Ejecuta las etapas indicadas con configuración y siembra v4 de ruta.

    La semilla fija la evolución y las particiones de los heats. Devuelve la
    población evaluada al cierre, el máximo observado y los registros por etapa.
    """
    rng = np.random.default_rng(semilla)
    poblacion = _sembrar(config, rng, ruta)
    cfg = config.a_config_evolucion()
    pits = config.a_dict()["pits"]
    ajustes = {nombre: valor for nombre, valor in config.a_kwargs_coches().items()
               if nombre not in pits}
    total = sum(etapa.generaciones for etapa in etapas)
    registros = []
    g = 0
    for etapa in etapas:
        mejor = -np.inf
        for _ in range(etapa.generaciones):
            aptitudes, vueltas = evaluar_curriculo(poblacion, etapa, semilla, g, pits=pits, **ajustes)
            mejor = max(mejor, float(aptitudes.max()))
            g += 1
            if g < total:
                poblacion = siguiente_generacion(poblacion, aptitudes, rng, cfg, g - 1, total)
        registros.append({"mejor_aptitud": mejor, "generaciones": etapa.generaciones,
                          "max_pasos": etapa.max_pasos, "tam_heat": etapa.tam_heat,
                          "evaluaciones": etapa.n_evaluaciones,
                          "finalistas_ultima_generacion": int(np.count_nonzero(np.any(vueltas >= 1, axis=0)))})
    return poblacion, max(r["mejor_aptitud"] for r in registros), registros


def _evaluar(config: Hiperparametros, fase: int, semillas: tuple[int, ...], piloto: bool,
             ruta: Path) -> dict:
    """Evalúa una configuración en las semillas solicitadas y devuelve su mediana.

    Fase 1 corre el screening. Fase 2 usa la etapa A con una evaluación por
    generación en piloto, y las repeticiones de referencia para el sweep.
    Ruta identifica la escudería v4. La duración se devuelve en segundos.
    """
    set_num_threads(1)
    inicio = perf_counter()
    validacion = []
    for semilla in semillas:
        if fase == 1:
            validacion.append(_screening(config, semilla))
        else:
            etapa = replace(ETAPAS["A"], generaciones=config.sesion.generaciones,
                            tam_heat=config.sesion.tam_heat, max_pasos=config.sesion.max_pasos,
                            n_evaluaciones=1 if piloto else ETAPAS["A"].n_evaluaciones)
            _, objetivo, registros = _correr_etapas(config, semilla, (etapa,), ruta)
            validacion.append({"semilla": semilla, "objetivo": objetivo, "etapa_a": registros[0]})
    return {"duracion_s": perf_counter() - inicio,
            "objetivo": median(r["objetivo"] for r in validacion), "validacion": validacion}


def _guardar_atomico(ruta: Path, escribir) -> None:
    """Escribe ruta con un reemplazo atómico en modo 0644. Devuelve None.

    escribir recibe el archivo temporal ya abierto y vuelca el contenido.
    El modo se fija en el temporal antes del reemplazo, así la ruta final
    nace con 0644 sea cual sea el umask y sin ventana con otro modo.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=ruta.parent, encoding="utf-8", delete=False) as archivo:
        temporal = Path(archivo.name)
        try:
            escribir(archivo)
            archivo.close()
            temporal.chmod(0o644)
            temporal.replace(ruta)
        finally:
            temporal.unlink(missing_ok=True)


def _guardar_json(ruta: Path, datos: dict) -> None:
    """Guarda datos como JSON en ruta mediante un reemplazo atómico. Devuelve None."""
    def escribir(archivo):
        """Vuelca datos como JSON con salto final. Devuelve None."""
        json.dump(datos, archivo, ensure_ascii=False, indent=2, allow_nan=False)
        archivo.write("\n")

    _guardar_atomico(ruta, escribir)


def _guardar_texto(ruta: Path, texto: str) -> None:
    """Guarda texto en ruta mediante un reemplazo atómico, modo 0644.

    Mismo patrón que _guardar_json para que lo lea otro usuario.
    Devuelve None.
    """
    _guardar_atomico(ruta, lambda archivo: archivo.write(texto))


def _abrir_estudio(salida: Path, fase: int, piloto: bool) -> optuna.Study:
    """Abre el estudio SQLite de salida para la fase y modalidad solicitadas."""
    salida.mkdir(parents=True, exist_ok=True)
    nombre = f"{'piloto' if piloto else 'optuna'}-fase-{fase}"
    return optuna.create_study(
        study_name=nombre, storage=f"sqlite:///{salida.resolve() / 'estudio.db'}",
        sampler=optuna.samplers.TPESampler(seed=42), direction="maximize", load_if_exists=True,
    )


def _buscar(estudio: optuna.Study, base: Hiperparametros, args: argparse.Namespace,
             semillas: tuple[int, ...]) -> None:
    """Evalúa el número solicitado de trials y guarda sus registros en JSON y SQLite.

    El coordinador propone candidatos por lotes. Los procesos solo evalúan y
    los resultados se incorporan en el orden de propuesta. Para mantener
    el tamaño de los lotes al reanudar se usa el mismo número de trabajadores.
    """
    with ProcessPoolExecutor(max_workers=args.trabajadores,
                             mp_context=multiprocessing.get_context("spawn")) as procesos:
        for inicio in range(0, args.trials, args.trabajadores):
            pendientes = []
            errores = []
            for _ in range(min(args.trabajadores, args.trials - inicio)):
                trial = estudio.ask()
                config = _sugerir(trial, args.fase, base, args.piloto)
                futuro = procesos.submit(_evaluar, config, args.fase, semillas,
                                          args.piloto, args.genomas_v4)
                pendientes.append((trial, config, futuro, perf_counter()))
            for trial, config, futuro, enviado in pendientes:
                registro = {"fase": args.fase, "trial": trial.number, "piloto": args.piloto,
                            "semillas": list(semillas), "hiperparametros": config.a_dict()}
                try:
                    registro.update(futuro.result())
                except Exception as exc:
                    registro["error"] = repr(exc)
                    registro["duracion_s"] = perf_counter() - enviado
                    trial.set_user_attr("resultado", registro)
                    estudio.tell(trial, state=optuna.trial.TrialState.FAIL)
                    errores.append(exc)
                else:
                    trial.set_user_attr("resultado", registro)
                    estudio.tell(trial, registro["objetivo"])
                ruta = args.salida / "trials" / f"{estudio.study_name}-{trial.number:04d}.json"
                _guardar_json(ruta, registro)
                print(json.dumps(registro, ensure_ascii=False), flush=True)
            if errores:
                raise RuntimeError("Falló la evaluación de un trial.") from errores[0]


def _confirmar(estudio: optuna.Study, salida: Path, ruta: Path) -> None:
    """Entrena los tres mejores trials y publica su validación y el preset.

    Estudio es la fase 2 completa. Ruta aporta la siembra v4. Se comparan
    poblaciones con la misma aptitud oficial y se elige por media de las
    tres pistas, con desempate por objetivo de fase 2 y número de trial.
    """
    trials = estudio.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if len(trials) < TRIALS_POR_FASE[2]:
        raise ValueError(f"Se requieren {TRIALS_POR_FASE[2]} trials completos de fase 2.")
    mejores = sorted(trials, key=attrgetter("value"), reverse=True)[:3]
    candidatos = []
    for trial in mejores:
        registro = trial.user_attrs["resultado"]
        config = Hiperparametros.desde_dict(registro["hiperparametros"])
        etapa_a = replace(ETAPAS["A"], tam_heat=config.sesion.tam_heat,
                          max_pasos=config.sesion.max_pasos)
        semilla = 42
        inicio = perf_counter()
        poblacion, _, etapas = _correr_etapas(
            config, semilla, (etapa_a, ETAPAS["B"], ETAPAS["C"]), ruta,
        )
        mediciones = {}
        for clave in ("monaco", "spa", "silverstone"):
            vueltas = np.empty(len(poblacion), dtype=np.int64)
            aptitud = evaluar_poblacion_heats(
                poblacion, semilla_generacion=np.random.SeedSequence([semilla, 999]),
                colisiones=True, max_pasos=MAX_PASOS_HEAT, vueltas=vueltas,
                pista=pista_por_nombre(clave), clave_clima=clave,
                n_oculta=config.engine.n_oculta, pits=config.a_dict()["pits"],
                stall_pasos=config.engine.stall_pasos, stall_avance_min=config.engine.stall_avance_min,
            )
            mediciones[clave] = {"finalistas": int(np.count_nonzero(vueltas >= 1)),
                                 "aptitud_media": float(aptitud.mean()),
                                 "mejor_aptitud": float(aptitud.max())}
        candidato = {
            **registro,
            "confirmacion": {"semilla": semilla, "duracion_s": perf_counter() - inicio,
                             "etapas": etapas, "pistas": mediciones,
                             "media_pistas": sum(m["aptitud_media"] for m in mediciones.values()) / len(mediciones),
                             "baseline_v4": BASELINE_V4},
        }
        candidatos.append(candidato)
        _guardar_json(salida / "trials" / f"confirmacion-{trial.number:04d}.json", candidato)
    ganador = max(candidatos, key=_orden_confirmacion)
    _escribir_informe(estudio, salida, candidatos, ganador)
    _guardar_json(salida / "mejores-optuna.json", ganador)


def _orden_confirmacion(candidato: dict) -> tuple[float, float, int]:
    """Devuelve la métrica de validación y los desempates del candidato."""
    return candidato["confirmacion"]["media_pistas"], candidato["objetivo"], -candidato["trial"]


def _escribir_informe(estudio: optuna.Study, salida: Path, candidatos: list[dict], ganador: dict) -> None:
    """Escribe en salida la tabla de trials y las mediciones de confirmación.

    Estudio aporta los trials de fase 2, candidatos aporta las tres validaciones
    y ganador aporta el número de trial y la configuración del preset.
    """
    lineas = ["# Estudio Optuna del motor", "",
              "| Fase | Trial | Estado | Objetivo | Duración (s) |",
              "|---|---|---|---|---|"]
    for fase, historial in ((1, _abrir_estudio(salida, 1, False)), (2, estudio)):
        for trial in historial.get_trials():
            resultado = trial.user_attrs.get("resultado", {})
            duracion = resultado.get("duracion_s")
            objetivo = "—" if trial.value is None else f"{trial.value:.6f}"
            tiempo = "—" if duracion is None else f"{duracion:.2f}"
            lineas.append(f"| {fase} | {trial.number} | {trial.state.name} | {objetivo} | {tiempo} |")
    lineas.extend(["", "## Confirmación en pista", "",
                   "| Trial | Pista | Genomas con ≥1 vuelta | Aptitud media | Mejor aptitud |",
                   "|---|---|---|---|---|"])
    for candidato in candidatos:
        for clave, datos in candidato["confirmacion"]["pistas"].items():
            lineas.append(
                f"| {candidato['trial']} | {clave} | {datos['finalistas']} | "
                f"{datos['aptitud_media']:.2f} | {datos['mejor_aptitud']:.2f} |"
            )
    lineas.extend(["", f"En la reevaluación v4 en Mónaco, {BASELINE_V4['genomas_con_vuelta']} de "
                   f"{BASELINE_V4['total_genomas']} genomas completaron al menos una vuelta. "
                   f"La mejor aptitud fue {BASELINE_V4['mejor_aptitud']:.2f}.",
                   "", f"En el formato corto del juego, {BASELINE_V4['finalistas_corto_10_vueltas']} "
                   "autos completaron las 10 vueltas.",
                   "", f"El trial {ganador['trial']} obtuvo la mayor aptitud media entre pistas.",
                   "", "```json", json.dumps(ganador["hiperparametros"], indent=2, ensure_ascii=False),
                   "```", ""])
    _guardar_texto(salida / "informe.md", "\n".join(lineas))


def main(argv: list[str] | None = None) -> int:
    """Ejecuta la fase solicitada en argv y devuelve el código de salida.

    Los pilotos usan estudios separados. La fase 2 hereda el mejor candidato
    de fase 1 de la misma modalidad. Solo la confirmación publica el preset.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--trials", type=int)
    parser.add_argument(
        "--trabajadores", type=int,
        help="Mantén fijo este valor entre reanudaciones para conservar el tamaño de los lotes.",
    )
    parser.add_argument("--semillas")
    parser.add_argument("--salida", type=Path, default=Path("estudios/optuna"))
    parser.add_argument("--genomas-v4", type=Path, default=SEMILLAS_REOXLAB)
    parser.add_argument("--piloto", action="store_true")
    parser.add_argument("--confirmar", action="store_true")
    args = parser.parse_args(argv)
    args.trials = args.trials if args.trials is not None else (1 if args.piloto else TRIALS_POR_FASE[args.fase])
    args.trabajadores = args.trabajadores if args.trabajadores is not None else (1 if args.piloto else 4)
    try:
        semillas = (tuple(int(s) for s in args.semillas.split(",")) if args.semillas is not None
                    else SEMILLAS_ESTUDIO[:1] if args.piloto else SEMILLAS_ESTUDIO)
        if len(set(semillas)) != len(semillas) or any(not 0 <= s <= 999999 for s in semillas):
            raise ValueError
    except ValueError:
        parser.error("--semillas espera enteros distintos de 0 a 999999 separados por comas.")
    if args.trials < 1 or args.trabajadores < 1 or (args.piloto and (args.trials != 1 or len(semillas) != 1)):
        parser.error("Se requieren trials y trabajadores positivos. Un piloto usa un trial y una semilla.")
    if args.confirmar and (args.piloto or args.fase != 2):
        parser.error("--confirmar requiere --fase 2 sin piloto.")
    if args.fase == 2 and not args.genomas_v4.is_file():
        parser.error(f"No se encontró la siembra v4 en {args.genomas_v4}.")

    estudio = _abrir_estudio(args.salida, args.fase, args.piloto)
    if args.confirmar:
        _confirmar(estudio, args.salida, args.genomas_v4)
        return 0
    base = Hiperparametros()
    if args.fase == 1:
        base = replace(base, sesion=replace(base.sesion, max_pasos=PASOS_SCREENING, semilla=semillas[0]))
    else:
        anterior = _abrir_estudio(args.salida, 1, args.piloto)
        if not anterior.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
            parser.error("La fase 2 requiere un trial completado de fase 1 de la misma modalidad.")
        base = Hiperparametros.desde_dict(anterior.best_trial.user_attrs["resultado"]["hiperparametros"])
        etapa = ETAPAS["A"]
        base = replace(base, sesion=replace(
            base.sesion, generaciones=2 if args.piloto else etapa.generaciones,
            tam_heat=etapa.tam_heat, max_pasos=2000 if args.piloto else etapa.max_pasos,
            semilla=semillas[0],
        ))
    _buscar(estudio, base, args, semillas)
    if args.piloto and args.fase == 2:
        _guardar_json(args.salida / "piloto-mejores.json", estudio.best_trial.user_attrs["resultado"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
