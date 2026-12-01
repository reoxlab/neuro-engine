"""Currículo escalar con tráfico creciente en Mónaco."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ambientes.coches import N_PARAMETROS_V4
from .entrenamiento_heats import MAX_PASOS_HEAT, SEMILLAS_REOXLAB, evaluar_poblacion_heats
from .evolucion import (
    ConfigEvolucion, cargar_checkpoint, estadisticas_generacion, guardar_checkpoint,
    siguiente_generacion,
)


@dataclass(frozen=True)
class Etapa:
    """Tamaño del heat, duración en generaciones, límite de pasos y repeticiones."""

    tam_heat: int
    generaciones: int
    max_pasos: int
    n_evaluaciones: int


ETAPAS = {
    "A": Etapa(5, 6, 9000, 2),
    "B": Etapa(10, 6, 12000, 2),
    "C": Etapa(20, 6, 18000, 3),
}
TOTAL_GENERACIONES = sum(etapa.generaciones for etapa in ETAPAS.values())
FINALISTAS = (17, 10, 5, 19)


def indices_finalistas(poblacion: np.ndarray, ruta: Path = SEMILLAS_REOXLAB) -> dict[int, int]:
    """Verifica los finalistas de la escudería en la población inicial.

    Lee los genomas de ruta y devuelve sus índices en la población, por índice de
    escudería. Si hay copias idénticas, toma la primera.
    """
    with np.load(ruta) as datos:
        genomas = datos["genomas"]
    indices = {}
    for indice in FINALISTAS:
        coincidencias = np.flatnonzero(np.all(poblacion == genomas[indice], axis=1))
        if not coincidencias.size:
            raise ValueError(f"Falta el finalista ReoxLab {indice} en la población inicial.")
        indices[indice] = int(coincidencias[0])
    return indices


def evaluar_curriculo(
    poblacion: np.ndarray, etapa: Etapa, semilla: int, generacion: int,
    **ajustes_heat,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve la aptitud media y las vueltas por repetición e individuo.

    Para la población y configuración de etapa dadas, cada repetición permuta
    todos los índices con una semilla derivada de semilla, generación y
    repetición. Cada individuo corre una vez por repetición. Ajustes_heat
    se pasa a evaluar_poblacion_heats para configurar pista, red y muro.
    """
    aptitudes = np.empty((etapa.n_evaluaciones, len(poblacion)))
    vueltas = np.empty(aptitudes.shape, dtype=np.int64)
    for repeticion in range(etapa.n_evaluaciones):
        aptitudes[repeticion] = evaluar_poblacion_heats(
            poblacion, semilla_generacion=np.random.SeedSequence([semilla, generacion, repeticion]),
            colisiones=True, max_pasos=etapa.max_pasos, tam_heat=etapa.tam_heat,
            vueltas=vueltas[repeticion], **ajustes_heat,
        )
    return aptitudes.mean(axis=0), vueltas


def entrenar_curriculo(
    poblacion: np.ndarray, cfg: ConfigEvolucion, rng: np.random.Generator, *,
    nombre: str, etapa: Etapa, semilla: int, inicio: int, generacion: int,
    salida: Path, finalistas: dict[int, int] | None = None,
    mejor_previa: float = -np.inf,
) -> list[dict]:
    """Entrena los ciclos pendientes de una etapa y devuelve sus registros.

    Nombre identifica la etapa y etapa contiene sus límites. Inicio y generación
    son índices globales. La población, cfg y rng conservan el estado evolutivo.
    Semilla determina las particiones. En salida se guarda el estado siguiente
    a cada evaluación. Finalistas vincula índices de escudería y población en
    la generación cero. Mejor_previa conserva el máximo al reanudar la etapa.
    Se cuenta como superviviente a quien completó una vuelta en algún heat.
    """
    fin = inicio + etapa.generaciones
    if len(poblacion) != cfg.tam_poblacion or not 0 <= inicio <= generacion < fin <= TOTAL_GENERACIONES:
        raise ValueError("Tamaño de población o rango de generaciones inválido.")
    historial = []
    for g in range(generacion, fin):
        aptitudes, vueltas = evaluar_curriculo(poblacion, etapa, semilla, g)
        registro = {"generacion": g, **estadisticas_generacion(aptitudes)}
        registro["supervivientes"] = int(np.count_nonzero(np.any(vueltas >= 1, axis=0)))
        if g == 0 and finalistas:
            registro["finalistas"] = {i: float(aptitudes[j]) for i, j in finalistas.items()}
        historial.append(registro)
        mejor_previa = max(mejor_previa, registro["max"])
        poblacion = siguiente_generacion(poblacion, aptitudes, rng, cfg, g, TOTAL_GENERACIONES)
        guardar_checkpoint(
            salida / f"checkpoint-gen-{g + 1:03d}", poblacion, g + 1, rng,
            meta={
                "ambiente": "coches", "observacion_version": 4, "fase": 3,
                "etapa": nombre, "inicio_etapa": inicio, "fin_etapa": fin,
                "semilla": semilla, "colisiones": True, "tam_heat": etapa.tam_heat,
                "n_evaluaciones": etapa.n_evaluaciones, "mejor_etapa": mejor_previa,
                "estadisticas": registro,
            },
            config=cfg, total_generaciones=TOTAL_GENERACIONES, max_pasos=etapa.max_pasos,
        )
        print(
            f"Gen {g}: max={registro['max']:.2f} media={registro['media']:.2f} "
            f"etapa={nombre} tam_heat={etapa.tam_heat} n_evaluaciones={etapa.n_evaluaciones}",
            flush=True,
        )
        for indice, aptitud in registro.get("finalistas", {}).items():
            print(f"Gen 0 etapa A finalista ReoxLab {indice}: aptitud={aptitud:.2f}", flush=True)
    print(
        f"Etapa {nombre}: mejor aptitud={mejor_previa:.2f} "
        f"supervivientes en la última generación={historial[-1]['supervivientes']}",
        flush=True,
    )
    return historial


def exportar_escuderia(checkpoint: Path, salida: Path) -> Path:
    """Reevalúa el checkpoint final de C y devuelve el directorio exportado.

    Checkpoint es la ruta base sin extensión. Salida es un directorio nuevo.
    Se usa la evaluación fija de v4 con semilla [42, 999], heats de 20 y
    6000 pasos. Se ordena por aptitud descendente con el argsort original
    y se guardan las primeras 100 filas con sus aptitudes.
    """
    poblacion, generacion, _, meta = cargar_checkpoint(checkpoint)
    if (meta.get("fase") != 3 or meta.get("etapa") != "C"
            or generacion != meta.get("fin_etapa")):
        raise ValueError("La exportación requiere un checkpoint final de C.")
    if poblacion.shape[0] < 100 or poblacion.shape[1:] != (N_PARAMETROS_V4,):
        raise ValueError("La exportación requiere al menos 100 genomas v4.")
    if salida.exists():
        raise FileExistsError(f"El directorio de exportación ya existe: {salida}")

    aptitudes = evaluar_poblacion_heats(
        poblacion, semilla_generacion=np.random.SeedSequence([42, 999]),
        colisiones=True, max_pasos=MAX_PASOS_HEAT,
    )
    orden = np.argsort(-aptitudes)[:100]
    metadatos = {
        "version_formato": 1, "nombre": "ReoxLab", "pista": "monaco",
        "semilla": 42, "generaciones": generacion, "combustible_kg": 120.0,
        "compuesto": "medio", "pits_activo": True, "muro": "reglas-v1",
        "n_parametros": N_PARAMETROS_V4, "mejor_aptitud": float(aptitudes[orden[0]]),
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=salida.parent) as temporal:
        carpeta = Path(temporal) / "ReoxLab"
        carpeta.mkdir()
        np.savez_compressed(carpeta / "genomas.npz", genomas=poblacion[orden],
                            aptitudes=aptitudes[orden])
        (carpeta / "escuderia.json").write_text(
            json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        carpeta.rename(salida)
    return salida
