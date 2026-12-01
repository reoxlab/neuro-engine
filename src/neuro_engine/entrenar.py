"""Entrenador genérico por línea de comandos para el motor de neuroevolución."""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
import time
from typing import Any
import numpy as np

from .ambiente import Ambiente
from .ambientes.coches import Coches
from .ambientes.cohetes import Cohetes
from .ambientes.naves import Naves
from .ambientes.serpientes import Serpientes
from .ambientes.voladores import Voladores
from .pista import Pista
from .precalentar import precalentar
from .evolucion import (
    ConfigEvolucion,
    cargar_checkpoint,
    estadisticas_generacion,
    guardar_checkpoint,
    inicializar_poblacion,
    siguiente_generacion,
)
from .entrenamiento_heats import evaluar_poblacion_heats
from .hiperparametros import (
    CAMPOS_COCHE_ENGINE, ENGINE_DEFECTO, SESION_DEFECTO, HiperparametrosEngine, HiperparametrosPits,
    HiperparametrosSesion, validar_plan_compuestos,
)
from .flota import evaluar_poblacion_lote

AMBIENTES: dict[str, type[Ambiente]] = {
    "coches": Coches,
    "cohetes": Cohetes,
    "voladores": Voladores,
    "serpientes": Serpientes,
    "naves": Naves,
}

_CAMPOS_CLI_COCHE = tuple(nombre for nombre in CAMPOS_COCHE_ENGINE if nombre != "coef_a")
_DEFAULT_AMBIENTE: str = "coches"
_DEFAULT_POBLACION: int = ENGINE_DEFECTO.tam_poblacion
_DEFAULT_GENERACIONES: int = SESION_DEFECTO.generaciones
_DEFAULT_SEMILLA: int = SESION_DEFECTO.semilla
_DEFAULT_P_MUT: float = ENGINE_DEFECTO.p_mut
_DEFAULT_SIGMA_INI: float = ENGINE_DEFECTO.sigma_ini
_DEFAULT_SIGMA_FIN: float = ENGINE_DEFECTO.sigma_fin
_DEFAULT_ELITES: int = ENGINE_DEFECTO.n_elites
_DEFAULT_TORNEO: int = ENGINE_DEFECTO.torneo_k

#: Warmup de flota/clima ya realizado en este proceso (idempotente).
_PRECALENTADO_FLOTA: bool = False


def _asegurar_precalentado_flota() -> None:
    """Calienta una sola vez por proceso los núcleos de flota/clima.

    Quien llama a ``entrenar(..., usar_flota=True)`` como librería no pasa
    por ``main()`` (que ya precalienta); sin esto pagaría la compilación
    JIT en la generación 0 con la caché fría.
    """
    global _PRECALENTADO_FLOTA
    if _PRECALENTADO_FLOTA:
        return
    precalentar()
    _PRECALENTADO_FLOTA = True


def _a_json(obj: Any) -> Any:
    """Convierte recursivamente valores de NumPy y contenedores a tipos JSON.

    Los valores ``None`` se conservan tal cual, los arreglos y tuplas pasan a
    listas de Python, los escalares de NumPy pasan a ``bool``, ``int`` o
    ``float`` nativos y los ``Path`` se convierten en cadenas.

    Args:
        obj: Objeto arbitrario a serializar.

    Returns:
        Estructura equivalente compuesta únicamente por tipos compatibles con
        ``json.dump``.
    """
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_a_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _a_json(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def resolver_pista(valor: str | None) -> Pista | None:
    """Resuelve el valor de ``--pista`` a una instancia de ``Pista``.

    - ``None`` o ``"defecto"``: devuelve ``None`` y el ambiente usa su pista
      por defecto.
    - Clave, nombre o alias de una de las 24 pistas de F1 (``"spa"``,
      ``"Suzuka"``, ``"Silverstone"``, ``"monaco"``...): se resuelve con
      ``registro_pistas.pista_por_nombre`` (Mónaco por defecto).
    - Ruta a un archivo ``.json`` / ``.csv``: ``Pista.cargar_json`` /
      ``Pista.cargar_csv`` con la polilínea central.

    Args:
        valor: Valor crudo de ``--pista``.

    Returns:
        Instancia de ``Pista`` o ``None`` para la pista por defecto.

    Raises:
        ValueError: Si el valor no se reconoce, si la ruta no existe o si
            la extensión no es ``.json`` ni ``.csv``.
    """
    if valor is None or valor == "defecto":
        return None
    # Pistas F1 por clave, nombre o alias (registro_pistas; Mónaco es la
    # pista por defecto del cargador). Si no es una pista conocida, se
    # sigue con la ruta a archivo .json/.csv de abajo.
    try:
        from .registro_pistas import pista_por_nombre
    except ImportError:
        pista_por_nombre = None  # type: ignore[assignment]
    if pista_por_nombre is not None:
        try:
            return pista_por_nombre(valor)
        except ValueError:
            pass
    ruta = Path(valor)
    if not ruta.exists():
        raise ValueError(f"--pista: no existe la ruta {valor!r}.")
    sufijo = ruta.suffix.lower()
    if sufijo == ".json":
        return Pista.cargar_json(ruta)
    if sufijo == ".csv":
        return Pista.cargar_csv(ruta)
    raise ValueError(
        f"--pista: extensión no soportada {sufijo!r} en {valor!r}; "
        "usa 'defecto', una pista F1 ('monaco', 'spa', 'Suzuka'...) "
        "o una ruta .json/.csv."
    )


def entrenar(
    ambiente: Ambiente,
    cfg: ConfigEvolucion,
    generaciones: int,
    semilla: int,
    max_pasos: int | None = None,
    dir_salida: str | Path | None = None,
    checkpoint_cada: int = 0,
    registrar_mejor_trayectoria: bool = False,
    verbose: bool = True,
    poblacion_inicial: np.ndarray | None = None,
    generacion_inicial: int = 0,
    rng_inicial: np.random.Generator | None = None,
    usar_flota: bool = False,
    *,
    n_oculta: int | None = None,
    pits: dict | None = None,
    tam_heat: int | None = None,
    n_salidas: int | None = None,
) -> dict[str, Any]:
    """Ejecuta un ciclo de neuroevolución determinista sobre un ambiente.

    En cada generación ``g`` evalúa al individuo ``i`` con la semilla
    determinista ``semilla + max(1000, cfg.tam_poblacion) * g + i``, calcula
    las estadísticas de aptitud, guarda checkpoints periódicos si se configura
    (incluyendo ``cfg``, ``total_generaciones`` y ``max_pasos`` efectivo) y
    construye la siguiente generación mediante elitismo, exploradores y torneo.

    La fuente de verdad del límite de pasos es ``ambiente.max_pasos``. Si
    ``max_pasos`` es ``None``, se utiliza el valor configurado en ``ambiente``;
    si se pasa un entero, se fija ``ambiente.max_pasos`` a ese valor al inicio.

    Cuando se reanuda desde un checkpoint (pasando ``poblacion_inicial``,
    ``generacion_inicial`` y ``rng_inicial``), el historial devuelto contiene
    únicamente las generaciones ejecutadas a partir de ``generacion_inicial``;
    el historial previo al checkpoint no se recupera.

    Args:
        ambiente: Instancia concreta de ``Ambiente`` a optimizar.
        cfg: Configuración evolutiva ``ConfigEvolucion``.
        generaciones: Número total de generaciones (índice final exclusivo).
        semilla: Semilla entera base para reproducibilidad determinista.
        max_pasos: Override opcional del límite de pasos por episodio. Si es
            ``None``, usa ``ambiente.max_pasos``.
        dir_salida: Directorio opcional donde guardar los checkpoints.
        checkpoint_cada: Frecuencia (en generaciones) de guardado de
            checkpoints. Si es ``0`` o negativo no se guardan checkpoints.
        registrar_mejor_trayectoria: Si es ``True``, ejecuta un episodio extra
            del mejor genoma de la última generación registrando su
            trayectoria bajo la clave ``mejor_trayectoria``.
        verbose: Si es ``True``, imprime una línea de progreso por generación.
        poblacion_inicial: Población opcional ya inicializada (por ejemplo,
            cargada de un checkpoint) con forma ``(tam_poblacion, n_parametros)``.
        generacion_inicial: Índice de generación inicial (base 0) al reanudar.
        rng_inicial: Generador ``np.random.Generator`` opcional ya inicializado
            (por ejemplo, restaurado desde un checkpoint).
        n_oculta: Ancho oculto para Coches. None conserva la red del ambiente.
        pits: Opciones del muro que se aplican antes de iniciar el entrenamiento.
        tam_heat: Si se indica, evalúa en heats escalares de hasta ese tamaño.
        n_salidas: Salidas de la red en los heats (2 o 3); solo tiene efecto
            con tam_heat. None conserva el histórico de dos salidas.
        usar_flota: Si es ``True`` (solo ambiente ``coches``), cada
            generación se evalúa por lotes con ``flota`` (N episodios en
            una sola llamada Numba con ``prange``) en lugar de episodio
            por episodio. Las aptitudes y telemetrías son idénticas al
            camino escalar (misma semilla por individuo); el camino
            escalar queda como referencia/fallback.

    Returns:
        Diccionario con claves ``meta``, ``historial``, ``mejor_genoma`` y
        ``mejor_aptitud``. Los metadatos indican la versión de la observación.

    Raises:
        ValueError: Si ``generaciones <= generacion_inicial`` o si la forma de
            ``poblacion_inicial`` no coincide con ``(cfg.tam_poblacion,
            ambiente.red.n_parametros)``.
    """
    if generacion_inicial < 0:
        raise ValueError("generacion_inicial no puede ser negativa.")
    if generaciones <= generacion_inicial:
        raise ValueError(
            f"generaciones ({generaciones}) debe ser mayor que "
            f"generacion_inicial ({generacion_inicial})."
        )

    if n_salidas is not None and tam_heat is None:
        raise ValueError("n_salidas solo tiene efecto con tam_heat.")
    n_salidas_heats: int | None = None
    if n_oculta is not None or pits is not None or tam_heat is not None:
        if not isinstance(ambiente, Coches):
            raise ValueError("La red configurable, los pits y los heats requieren Coches.")
        if tam_heat is not None:
            n_salidas_heats = 2 if n_salidas is None else n_salidas
        ambiente.configurar_estrategia(n_oculta, pits, n_salidas=n_salidas_heats)
    if tam_heat is not None:
        HiperparametrosSesion(tam_heat=tam_heat)
        if usar_flota or registrar_mejor_trayectoria or not ambiente.trafico_en_obs:
            raise ValueError("Los heats requieren observación v4 y evaluación escalar sin trayectoria.")

    if max_pasos is not None:
        ambiente.max_pasos = int(max_pasos)
    max_pasos_efectivo = int(ambiente.max_pasos)
    stride_semilla = max(1000, cfg.tam_poblacion)

    n_parametros = int(ambiente.red.n_parametros)
    rng = rng_inicial if rng_inicial is not None else np.random.default_rng(semilla)

    if poblacion_inicial is not None:
        poblacion = np.array(poblacion_inicial, dtype=np.float64, copy=True)
        forma_esperada = (cfg.tam_poblacion, n_parametros)
        if poblacion.shape != forma_esperada:
            # El ambiente adapta las entradas nuevas y, si aplica, el freno.
            if (
                poblacion.ndim == 2
                and poblacion.shape[0] == cfg.tam_poblacion
                and hasattr(ambiente, "adaptar_genoma")
            ):
                n_orig = poblacion.shape[1]
                try:
                    poblacion = np.array(
                        [ambiente.adaptar_genoma(g) for g in poblacion],
                        dtype=np.float64,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Forma de poblacion_inicial inválida: {poblacion.shape}, "
                        f"se esperaba {forma_esperada}."
                    ) from exc
                print(
                    f"Aviso: población ({n_orig} parámetros) adaptada a "
                    f"{n_parametros} parámetros."
                )
            else:
                raise ValueError(
                    f"Forma de poblacion_inicial inválida: {poblacion.shape}, "
                    f"se esperaba {forma_esperada}."
                )
    else:
        poblacion = inicializar_poblacion(
            rng,
            cfg.tam_poblacion,
            n_parametros,
            cfg.escala_ini,
        )

    ruta_salida = Path(dir_salida) if dir_salida is not None else None
    if ruta_salida is not None and checkpoint_cada > 0:
        ruta_salida.mkdir(parents=True, exist_ok=True)

    historial: list[dict[str, Any]] = []
    mejor_genoma_final = np.zeros(n_parametros, dtype=np.float64)
    mejor_aptitud_final = float("-inf")

    if usar_flota:
        if ambiente.nombre != "coches":
            raise ValueError(
                "usar_flota solo está soportado con el ambiente "
                "'coches', no con %r." % (ambiente.nombre,)
            )
        if ambiente.pits_activo and ambiente.cambio_ruedas and any(
            nombre != ambiente.compuesto_inicial for nombre in ambiente.plan_compuestos
        ):
            raise ValueError("Un plan que cambia de compuesto requiere evaluación escalar.")
        # Warmup idempotente (una vez por proceso): quien llama como
        # librería no pasa por main(), que ya precalienta.
        _asegurar_precalentado_flota()

    meta_coches = {}
    if isinstance(ambiente, Coches) and checkpoint_cada > 0:
        ajustes_engine = {
            nombre: ambiente.capas[1] if nombre == "n_oculta" else getattr(ambiente, nombre)
            for nombre in CAMPOS_COCHE_ENGINE
        }
        ajustes_pits = {
            campo.name: getattr(ambiente, campo.name) for campo in fields(HiperparametrosPits)
        }
        meta_coches = {"ajustes_engine": ajustes_engine, "ajustes_pits": ajustes_pits,
                       "tam_heat": tam_heat, "n_salidas": n_salidas_heats}

    for g in range(generacion_inicial, generaciones):
        aptitudes = np.empty(cfg.tam_poblacion, dtype=np.float64)
        telemetrias: list[dict[str, Any]] = []

        if tam_heat is not None:
            vueltas = np.empty(cfg.tam_poblacion, dtype=np.int64)
            aptitudes = evaluar_poblacion_heats(
                poblacion, semilla_generacion=np.random.SeedSequence([semilla, g]),
                colisiones=True, max_pasos=max_pasos_efectivo, tam_heat=tam_heat,
                pista=ambiente.pista, clave_clima=getattr(ambiente.pista, "clave_pista", "monaco"),
                coef_a=ambiente.coef_a, coef_b=ambiente.coef_b,
                coef_c=ambiente.coef_c, coef_d=ambiente.coef_d,
                bonus_vuelta=ambiente.bonus_vuelta, n_oculta=ambiente.capas[1],
                pits={campo.name: getattr(ambiente, campo.name) for campo in fields(HiperparametrosPits)},
                stall_pasos=ambiente.stall_pasos, stall_avance_min=ambiente.stall_avance_min,
                vueltas=vueltas, n_salidas=n_salidas_heats,
            )
            telemetrias = [{"aptitud": float(a), "vueltas": int(v)} for a, v in zip(aptitudes, vueltas)]
        elif usar_flota:
            semillas_gen = [
                int(semilla) + stride_semilla * g + i
                for i in range(cfg.tam_poblacion)
            ]
            aptitudes, telemetrias = evaluar_poblacion_lote(
                ambiente,
                poblacion,
                semillas_gen,
                max_pasos=max_pasos_efectivo,
            )
            aptitudes = np.asarray(aptitudes, dtype=np.float64)
        else:
            for i in range(cfg.tam_poblacion):
                seed_ep = int(semilla) + stride_semilla * g + i
                resultado_ep = ambiente.ejecutar_episodio(
                    poblacion[i],
                    max_pasos=max_pasos_efectivo,
                    seed=seed_ep,
                )
                aptitudes[i] = float(resultado_ep["aptitud"])
                telemetrias.append(resultado_ep["telemetria"])

        stats = estadisticas_generacion(aptitudes)
        idx_mejor = int(np.argmax(aptitudes))
        mejor_genoma_gen = poblacion[idx_mejor].copy()
        mejor_aptitud_gen = float(aptitudes[idx_mejor])

        registro: dict[str, Any] = {
            "generacion": int(g),
            "max": float(stats["max"]),
            "media": float(stats["media"]),
            "mediana": float(stats["mediana"]),
            "min": float(stats["min"]),
            "desviacion": float(stats["desviacion"]),
            "mejor_telemetria": _a_json(telemetrias[idx_mejor]),
        }

        if verbose:
            print(
                f"Gen {g}: max={stats['max']:.2f} media={stats['media']:.2f} "
                f"mediana={stats['mediana']:.2f} min={stats['min']:.2f} "
                f"desv={stats['desviacion']:.2f}"
            )

        es_ultima = g == generaciones - 1

        if es_ultima and registrar_mejor_trayectoria:
            seed_tray = int(semilla) + stride_semilla * g + idx_mejor
            res_tray = ambiente.ejecutar_episodio(
                mejor_genoma_gen,
                max_pasos=max_pasos_efectivo,
                registrar_trayectoria=True,
                seed=seed_tray,
            )
            registro["mejor_trayectoria"] = _a_json(res_tray["trayectoria"])

        historial.append(registro)
        mejor_genoma_final = mejor_genoma_gen
        mejor_aptitud_final = mejor_aptitud_gen

        debe_guardar_ckpt = (
            ruta_salida is not None
            and checkpoint_cada > 0
            and (g + 1) % checkpoint_cada == 0
        )

        if not es_ultima or debe_guardar_ckpt:
            poblacion = siguiente_generacion(
                poblacion,
                aptitudes,
                rng,
                cfg,
                g,
                generaciones,
            )

        if debe_guardar_ckpt:
            assert ruta_salida is not None
            ruta_ckpt = ruta_salida / f"checkpoint-gen-{g + 1:03d}"
            guardar_checkpoint(
                ruta_ckpt,
                poblacion,
                g + 1,
                rng,
                meta={
                    "ambiente": ambiente.nombre,
                    "semilla": int(semilla),
                    "generacion": int(g + 1),
                    **meta_coches,
                },
                config=cfg,
                total_generaciones=int(generaciones),
                max_pasos=max_pasos_efectivo,
            )

    viento_ambiente = getattr(ambiente, "viento", None)
    meta: dict[str, Any] = {
        "ambiente": ambiente.nombre,
        "semilla": int(semilla),
        "generaciones": int(generaciones),
        "tam_poblacion": int(cfg.tam_poblacion),
        "max_pasos": max_pasos_efectivo,
        "n_parametros": n_parametros,
        "capas": [int(c) for c in ambiente.red.capas],
        "viento_semilla": (
            int(viento_ambiente.semilla) if viento_ambiente is not None else None
        ),
        "clima": _a_json(getattr(ambiente, "clima", None)),
        "observacion_version": (
            4 if getattr(ambiente, "trafico_en_obs", False) else
            3 if getattr(ambiente, "combustible_en_obs", False) else
            2 if getattr(ambiente, "viento_en_obs", False) else 1
        ),
    }

    return {
        "meta": meta,
        "historial": historial,
        "mejor_genoma": [float(v) for v in mejor_genoma_final],
        "mejor_aptitud": float(mejor_aptitud_final),
    }


def guardar_log(resultado: dict[str, Any], ruta: str | Path) -> None:
    """Guarda el diccionario de resultados del entrenamiento como JSON.

    Convierte recursivamente todos los valores de NumPy a tipos nativos de
    Python mediante ``_a_json`` y escribe el archivo con sangría de 2 espacios.

    Args:
        resultado: Diccionario devuelto por ``entrenar``.
        ruta: Ruta destino del archivo JSON.
    """
    ruta_archivo = Path(ruta)
    ruta_archivo.parent.mkdir(parents=True, exist_ok=True)
    datos = _a_json(resultado)
    with ruta_archivo.open("w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=2, ensure_ascii=False)


def _crear_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de la interfaz CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Entrenador genérico de neuroevolución para los ambientes de "
            "neuro_engine."
        ),
    )
    parser.add_argument(
        "--ambiente",
        choices=list(AMBIENTES.keys()),
        default=None,
        help="Ambiente a entrenar (por defecto: coches).",
    )
    parser.add_argument(
        "--poblacion",
        type=int,
        default=None,
        help="Tamaño de la población (por defecto: 200).",
    )
    parser.add_argument(
        "--generaciones",
        type=int,
        default=None,
        help=(
            "Número total de generaciones (por defecto: 27; con --resume se "
            "usa el total guardado, salvo extensión explícita con un valor mayor)."
        ),
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=None,
        help="Semilla aleatoria base para determinismo (por defecto: 42).",
    )
    parser.add_argument(
        "--max-pasos",
        type=int,
        default=None,
        help=(
            "Número máximo de pasos por episodio "
            "(si no se indica, usa el default del ambiente)."
        ),
    )
    parser.add_argument(
        "--pista",
        type=str,
        default=None,
        help=(
            "Pista para coches: 'defecto' (por defecto), una de las 24 "
            "pistas de F1 por clave, nombre o alias ('monaco', 'spa', "
            "'Suzuka', 'Silverstone'...) o ruta a un archivo "
            ".json/.csv con la polilínea central. No forma parte de la "
            "configuración del checkpoint: con --resume se aplica al "
            "construir el ambiente."
        ),
    )
    parser.add_argument(
        "--salida",
        type=str,
        default=None,
        help="Directorio de salida para log.json y checkpoints (opcional).",
    )
    parser.add_argument(
        "--checkpoint-cada",
        type=int,
        default=0,
        help="Frecuencia en generaciones para guardar checkpoints (0 desactiva).",
    )
    parser.add_argument(
        "--p-mut",
        type=float,
        default=None,
        help="Probabilidad de mutación por gen (por defecto: 0.35).",
    )
    parser.add_argument(
        "--sigma-ini",
        type=float,
        default=None,
        help="Desviación estándar inicial de mutación (por defecto: 0.25).",
    )
    parser.add_argument(
        "--sigma-fin",
        type=float,
        default=None,
        help="Desviación estándar final de mutación (por defecto: 0.05).",
    )
    parser.add_argument(
        "--elites",
        type=int,
        default=None,
        help="Cantidad de genomas élite conservados intactos (por defecto: 4).",
    )
    parser.add_argument(
        "--torneo",
        type=int,
        default=None,
        help="Tamaño del torneo de selección (por defecto: 4).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Ruta base de un checkpoint para continuar desde esa generación. "
            "Restaura la configuración evolutiva, max_pasos y semilla "
            "guardados (manda lo guardado con aviso si un flag CLI difiere; "
            "--generaciones mayor que el total guardado se acepta con aviso "
            "como extensión explícita; el historial previo no se recupera)."
        ),
    )
    parser.add_argument(
        "--trayectoria",
        action="store_true",
        help="Registra la trayectoria del mejor individuo de la última generación.",
    )
    parser.add_argument(
        "--viento-semilla",
        type=int,
        default=None,
        help=(
            "Semilla del campo de viento (solo --ambiente coches): misma "
            "semilla, mismo viento. Sin ella no hay viento."
        ),
    )
    parser.add_argument(
        "--clave-clima",
        type=str,
        default=None,
        help=(
            "Clave de pista F1 para muestrear el clima del día "
            "(solo --ambiente coches): lluvia, nieve y viento base según "
            "los parámetros reales de la sede. Sin ella no hay clima."
        ),
    )
    parser.add_argument(
        "--semilla-clima",
        type=int,
        default=None,
        help=(
            "Semilla del muestreo del clima (solo --ambiente coches, con "
            "--clave-clima): misma semilla, mismo clima. Por defecto 42."
        ),
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help=(
            "Modo legacy (solo --ambiente coches): observación v1 "
            "(8 entradas, red 8→6→2, 68 parámetros), sin reversa ni viento."
        ),
    )
    parser.add_argument(
        "--sin-precalentar",
        action="store_true",
        help=(
            "No precalentar los núcleos Numba al arranque (por defecto se "
            "compilan/cargan todos antes de construir el ambiente; con "
            "caché caliente el coste es de milisegundos)."
        ),
    )
    parser.add_argument(
        "--evaluacion-lote",
        action="store_true",
        help=(
            "Evaluar cada generación por lotes con flota (Numba, prange "
            "sobre los autos; solo --ambiente coches): mismas aptitudes "
            "que el camino escalar, varias veces más rápido."
        ),
    )
    for nombre in _CAMPOS_CLI_COCHE:
        flag = "--stall-avance" if nombre == "stall_avance_min" else "--" + nombre.replace("_", "-")
        parser.add_argument(flag, dest=nombre, type=type(getattr(ENGINE_DEFECTO, nombre)))
    parser.add_argument("--tam-heat", type=int, help="Activa la evaluación escalar en heats.")
    parser.add_argument("--n-salidas", type=int, choices=(2, 3), default=None,
                        help="Salidas de la red con --tam-heat (2 por defecto; 3 usa pedales).")
    for campo in fields(HiperparametrosPits):
        nombre = campo.name
        flag = "--" + nombre.replace("_", "-")
        flags = [flag] if nombre.startswith("pit_") else [flag, "--pit-" + flag[2:]]
        if nombre == "d_umbral_parada":
            flags.append("--pit-umbral-parada")
        if nombre == "plan_compuestos":
            parser.add_argument(*flags, dest=nombre, nargs="*", choices=campo.metadata["ui"])
        elif nombre == "compuesto_inicial":
            parser.add_argument(*flags, dest=nombre, choices=campo.metadata["ui"])
        elif isinstance(campo.default, bool):
            negativo = "--sin-cambio-ruedas" if nombre == "cambio_ruedas" else "--sin-reparar"
            grupo = parser.add_mutually_exclusive_group()
            grupo.add_argument(*flags, dest=nombre, action="store_true", default=None)
            grupo.add_argument(negativo, dest=nombre, action="store_false")
        else:
            parser.add_argument(*flags, dest=nombre, type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de la línea de comandos para entrenar un ambiente.

    Reglas de ``--max-pasos``:
        ``ambiente.max_pasos`` es la única fuente de verdad. Si se indica
        ``--max-pasos``, el ambiente se construye con ese límite; si se omite,
        se usa el valor por defecto propio de cada ambiente.

    Reglas de ``--pista``:
        ``--pista`` elige el circuito de los coches: ``defecto`` (la pista
        por defecto), ``monaco`` (``pista_monaco()`` de ``neuro_engine.pista``,
        importada perezosamente) o la ruta a un archivo ``.json`` / ``.csv``
        con la polilínea central (``Pista.cargar_json`` / ``Pista.cargar_csv``).
        La pista NO forma parte de la configuración guardada en el checkpoint:
        con ``--resume`` se aplica al construir el ambiente, por lo que una
        misma población puede seguir evolucionando en otra pista. Solo tiene
        sentido con ``--ambiente coches``.

    Reglas de ``--resume``:
        Al reanudar desde un checkpoint se restauran población, generación,
        estado exacto del RNG y la configuración guardada (``ConfigEvolucion``,
        ``max_pasos``, ``semilla``, ``ambiente`` y ``total_generaciones``).
        Los checkpoints de coches guardan también la arquitectura, estrategia,
        coeficientes, criterios de estancamiento y tamaño de heat.
        Lo guardado manda: si algún flag CLI difiere de lo guardado, se imprime
        un aviso por cada diferencia y se usa el valor guardado. Excepción:
        ``--generaciones`` estrictamente mayor que el total guardado se acepta
        con aviso como extensión explícita; un valor menor o igual distinto se
        ignora con aviso y se conserva el total guardado. Si el checkpoint es
        antiguo y no trae configuración, se avisa y se usan los flags CLI como
        antes. Limitación: el historial de generaciones previas al checkpoint
        no se recupera en el nuevo ``log.json``.

    Args:
        argv: Lista opcional de argumentos CLI; si es ``None`` usa ``sys.argv``.

    Returns:
        Código de salida entero (``0`` en ejecución exitosa).
    """
    parser = _crear_parser()
    args = parser.parse_args(argv)

    poblacion_ini: np.ndarray | None = None
    ckpt_meta: dict = {}
    gen_ini = 0
    rng_ini: np.random.Generator | None = None

    nombre_ambiente = (
        args.ambiente if args.ambiente is not None else _DEFAULT_AMBIENTE
    )
    semilla = int(args.semilla) if args.semilla is not None else _DEFAULT_SEMILLA
    generaciones = (
        int(args.generaciones)
        if args.generaciones is not None
        else _DEFAULT_GENERACIONES
    )
    max_pasos_efectivo: int | None = (
        int(args.max_pasos) if args.max_pasos is not None else None
    )

    if args.resume is not None:
        poblacion_ini, gen_ini, rng_ini, ckpt_meta = cargar_checkpoint(
            args.resume
        )
        if "config_evolucion" in ckpt_meta:
            cfg = ConfigEvolucion(**ckpt_meta["config_evolucion"])

            if "ambiente" in ckpt_meta:
                amb_guardado = str(ckpt_meta["ambiente"])
                if args.ambiente is not None and args.ambiente != amb_guardado:
                    print(
                        f"Aviso (--resume): --ambiente={args.ambiente!r} difiere "
                        f"del guardado ({amb_guardado!r}); se usa lo guardado."
                    )
                nombre_ambiente = amb_guardado

            if "semilla" in ckpt_meta:
                semilla_guardada = int(ckpt_meta["semilla"])
                if args.semilla is not None and int(args.semilla) != semilla_guardada:
                    print(
                        f"Aviso (--resume): --semilla={args.semilla} difiere "
                        f"de la guardada ({semilla_guardada}); se usa lo guardado."
                    )
                semilla = semilla_guardada

            if "max_pasos" in ckpt_meta:
                max_pasos_guardado = int(ckpt_meta["max_pasos"])
                if (
                    args.max_pasos is not None
                    and int(args.max_pasos) != max_pasos_guardado
                ):
                    print(
                        f"Aviso (--resume): --max-pasos={args.max_pasos} difiere "
                        f"del guardado ({max_pasos_guardado}); se usa lo guardado."
                    )
                max_pasos_efectivo = max_pasos_guardado

            comparaciones_int = [
                ("--poblacion", args.poblacion, cfg.tam_poblacion),
                ("--elites", args.elites, cfg.n_elites),
                ("--torneo", args.torneo, cfg.torneo_k),
            ]
            for flag, val_cli, val_guardado in comparaciones_int:
                if val_cli is not None and int(val_cli) != val_guardado:
                    print(
                        f"Aviso (--resume): {flag}={val_cli} difiere del "
                        f"guardado ({val_guardado}); se usa lo guardado."
                    )

            comparaciones_float = [
                ("--p-mut", args.p_mut, cfg.p_mut),
                ("--sigma-ini", args.sigma_ini, cfg.sigma_ini),
                ("--sigma-fin", args.sigma_fin, cfg.sigma_fin),
            ]
            for flag, val_cli, val_guardado in comparaciones_float:
                if val_cli is not None and not math.isclose(
                    float(val_cli), val_guardado, rel_tol=1e-9, abs_tol=1e-12
                ):
                    print(
                        f"Aviso (--resume): {flag}={val_cli} difiere del "
                        f"guardado ({val_guardado}); se usa lo guardado."
                    )

            if "total_generaciones" in ckpt_meta:
                total_guardado = int(ckpt_meta["total_generaciones"])
                if args.generaciones is None:
                    generaciones = total_guardado
                elif int(args.generaciones) > total_guardado:
                    generaciones = int(args.generaciones)
                    print(
                        f"Aviso (--resume): --generaciones={generaciones} "
                        f"extiende el total guardado ({total_guardado}); se "
                        f"acepta como extensión explícita."
                    )
                elif int(args.generaciones) != total_guardado:
                    print(
                        f"Aviso (--resume): --generaciones={args.generaciones} "
                        f"es menor o igual que el total guardado ({total_guardado}); "
                        f"se ignora y se usa {total_guardado}."
                    )
                    generaciones = total_guardado
                else:
                    generaciones = total_guardado
        else:
            print(
                "Aviso (--resume): el checkpoint es antiguo y no contiene "
                "configuración evolutiva; se usarán los argumentos CLI."
            )
            cfg = ConfigEvolucion(
                tam_poblacion=int(poblacion_ini.shape[0]),
                n_elites=int(args.elites) if args.elites is not None else _DEFAULT_ELITES,
                torneo_k=int(args.torneo) if args.torneo is not None else _DEFAULT_TORNEO,
                p_mut=float(args.p_mut) if args.p_mut is not None else _DEFAULT_P_MUT,
                sigma_ini=(
                    float(args.sigma_ini)
                    if args.sigma_ini is not None
                    else _DEFAULT_SIGMA_INI
                ),
                sigma_fin=(
                    float(args.sigma_fin)
                    if args.sigma_fin is not None
                    else _DEFAULT_SIGMA_FIN
                ),
            )
    else:
        cfg = ConfigEvolucion(
            tam_poblacion=(
                int(args.poblacion)
                if args.poblacion is not None
                else _DEFAULT_POBLACION
            ),
            n_elites=int(args.elites) if args.elites is not None else _DEFAULT_ELITES,
            torneo_k=int(args.torneo) if args.torneo is not None else _DEFAULT_TORNEO,
            p_mut=float(args.p_mut) if args.p_mut is not None else _DEFAULT_P_MUT,
            sigma_ini=(
                float(args.sigma_ini)
                if args.sigma_ini is not None
                else _DEFAULT_SIGMA_INI
            ),
            sigma_fin=(
                float(args.sigma_fin)
                if args.sigma_fin is not None
                else _DEFAULT_SIGMA_FIN
            ),
        )

    try:
        pista = resolver_pista(args.pista)
    except ValueError as exc:
        parser.error(str(exc))
    if pista is not None and nombre_ambiente != "coches":
        parser.error(
            "--pista solo se aplica al ambiente 'coches', "
            f"no a {nombre_ambiente!r}."
        )

    if (args.viento_semilla is not None or args.legacy) and nombre_ambiente != "coches":
        parser.error("--viento-semilla y --legacy solo se aplican a --ambiente coches.")

    if (
        args.clave_clima is not None or args.semilla_clima is not None
    ) and nombre_ambiente != "coches":
        parser.error(
            "--clave-clima y --semilla-clima solo se aplican a --ambiente coches."
        )

    if args.semilla_clima is not None and args.clave_clima is None:
        parser.error(
            "--semilla-clima sin --clave-clima no tiene efecto: "
            "pasa --clave-clima <pista> para muestrear el clima."
        )

    if args.evaluacion_lote and nombre_ambiente != "coches":
        parser.error("--evaluacion-lote solo se aplica a --ambiente coches.")

    clase_ambiente = AMBIENTES[nombre_ambiente]
    kwargs_ambiente: dict[str, Any] = {}
    if max_pasos_efectivo is not None:
        kwargs_ambiente["max_pasos"] = max_pasos_efectivo
    if pista is not None:
        kwargs_ambiente["pista"] = pista
    if nombre_ambiente == "coches":
        if args.viento_semilla is not None:
            kwargs_ambiente["semilla_viento"] = int(args.viento_semilla)
        if args.clave_clima is not None:
            kwargs_ambiente["clave_clima"] = str(args.clave_clima)
        if args.semilla_clima is not None:
            kwargs_ambiente["semilla_clima"] = int(args.semilla_clima)
        if args.legacy:
            kwargs_ambiente["legacy"] = True
    ajustes_engine = {
        nombre: getattr(args, nombre) for nombre in _CAMPOS_CLI_COCHE
        if getattr(args, nombre) is not None
    }
    ajustes_pits = {
        campo.name: getattr(args, campo.name) for campo in fields(HiperparametrosPits)
        if getattr(args, campo.name) is not None
    }
    try:
        HiperparametrosEngine(**ajustes_engine)
        HiperparametrosPits(**ajustes_pits)
        HiperparametrosSesion(tam_heat=args.tam_heat if args.tam_heat is not None else SESION_DEFECTO.tam_heat)
    except ValueError as exc:
        parser.error(str(exc))
    if nombre_ambiente != "coches" and (ajustes_engine or ajustes_pits or args.tam_heat is not None):
        parser.error("Los ajustes de red, aptitud, pits y heats requieren --ambiente coches.")
    for grupo, ajustes in (("ajustes_engine", ajustes_engine), ("ajustes_pits", ajustes_pits)):
        guardados = ckpt_meta.get(grupo, {})
        for nombre in ajustes.keys() & guardados.keys():
            if ajustes[nombre] != guardados[nombre]:
                print(f"Aviso (--resume): {nombre} difiere del guardado; se usa lo guardado.")
        ajustes.update(guardados)
    tam_heat = ckpt_meta.get("tam_heat", args.tam_heat)
    if args.tam_heat is not None and args.tam_heat != tam_heat:
        print("Aviso (--resume): --tam-heat difiere del guardado; se usa lo guardado.")
    if "n_salidas" in ckpt_meta:
        n_salidas = ckpt_meta["n_salidas"]
    elif ckpt_meta.get("tam_heat") is not None:
        # Checkpoint de heats anterior a m6: siempre fue de 2 salidas.
        n_salidas = 2
    else:
        n_salidas = args.n_salidas
    if args.n_salidas is not None and args.n_salidas != n_salidas:
        print("Aviso (--resume): --n-salidas difiere del guardado; se usa lo guardado.")
    if n_salidas is not None and tam_heat is None:
        parser.error("--n-salidas requiere --tam-heat.")
    if tam_heat is not None and (args.evaluacion_lote or args.legacy or args.trayectoria):
        parser.error("--tam-heat requiere observación v4 y evaluación escalar sin trayectoria.")
    if "plan_compuestos" in ajustes_pits:
        try:
            ajustes_pits["plan_compuestos"] = validar_plan_compuestos(ajustes_pits["plan_compuestos"])
        except ValueError as exc:
            parser.error(str(exc))
    valores_pits = HiperparametrosPits()
    if args.evaluacion_lote and any(
        valor != getattr(valores_pits, nombre)
        for nombre, valor in ajustes_pits.items()
        if nombre not in ("compuesto_inicial", "plan_compuestos")
    ):
        parser.error("La estrategia de pits configurable requiere evaluación escalar.")
    kwargs_ambiente.update(ajustes_engine)
    kwargs_ambiente.update(ajustes_pits)
    # Precalentamiento Numba: compila (caché fría) o carga (caché caliente)
    # todos los núcleos antes del trabajo real, para que la primera
    # generación no pague la compilación JIT repartida entre sus pasos.
    if not args.sin_precalentar:
        t_ini_precalentar = time.perf_counter()
        if nombre_ambiente == "coches":
            tiempos_precalentar = precalentar()
        else:
            # Solo el núcleo genérico (red + rayos + colisiones): los
            # núcleos de flota y clima solo los usa el ambiente coches.
            from .precalentar import KERNELS, NUCLEOS_SOLO_COCHES

            genericos = [
                nombre
                for nombre, _ in KERNELS
                if nombre not in NUCLEOS_SOLO_COCHES
            ]
            tiempos_precalentar = precalentar(solo=genericos)
        print(
            "Precalentamiento Numba: "
            f"{len(tiempos_precalentar)} núcleos en "
            f"{time.perf_counter() - t_ini_precalentar:.2f} s"
        )
    ambiente = clase_ambiente(**kwargs_ambiente)

    dir_salida = Path(args.salida) if args.salida is not None else None
    if dir_salida is not None:
        dir_salida.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    resultado = entrenar(
        ambiente=ambiente,
        cfg=cfg,
        generaciones=generaciones,
        semilla=semilla,
        max_pasos=max_pasos_efectivo,
        dir_salida=dir_salida,
        checkpoint_cada=int(args.checkpoint_cada),
        registrar_mejor_trayectoria=bool(args.trayectoria),
        verbose=True,
        poblacion_inicial=poblacion_ini,
        generacion_inicial=gen_ini,
        rng_inicial=rng_ini,
        usar_flota=bool(args.evaluacion_lote),
        tam_heat=tam_heat,
        n_salidas=n_salidas,
    )
    tiempo_total = time.perf_counter() - t0

    if dir_salida is not None:
        guardar_log(resultado, dir_salida / "log.json")

    print(
        f"Entrenamiento finalizado ({ambiente.nombre}): "
        f"mejor_aptitud={resultado['mejor_aptitud']:.4f}, "
        f"tiempo_total={tiempo_total:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
