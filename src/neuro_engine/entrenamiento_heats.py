"""Neuroevolución escalar por heats en Mónaco con tráfico, boxes y daño."""

from collections.abc import Callable
from pathlib import Path
import time

import numpy as np

from .ambientes.coches import (
    N_PARAMETROS_V4,
    N_PARAMETROS_V5,
    expandir_poblacion_a_v4,
    expandir_poblacion_a_v5,
)
from .carrera import Carrera
from .evolucion import (
    ConfigEvolucion,
    estadisticas_generacion,
    guardar_checkpoint,
    siguiente_generacion,
)
from .hiperparametros import ENGINE_DEFECTO, parametros_engine
from .pista import Pista, pista_monaco
from .registro_pistas import normalizar_clave

AUTOS_POR_HEAT = 20
MAX_PASOS_HEAT = 6000
SEMILLAS_REOXLAB = Path("../autodromo/escuderias/ReoxLab/genomas.npz")
GENERACIONES_POR_FASE = {1: 5, 2: 12}


def sembrar_poblacion(
    ruta: str | Path, rng: np.random.Generator, *, n_salidas: int = 2,
) -> np.ndarray:
    """Carga 100 genomas de ruta y devuelve sus expansiones y 100 mutantes.

    Con dos salidas expande a v4 (98) y con tres a v5 (105): el freno nace
    con pesos cero y sesgo −6. Cada mutante elige un padre uniformemente
    con reemplazo mediante rng y recibe ruido gaussiano independiente de
    desviación estándar 0.05.
    """
    if n_salidas not in (2, 3):
        raise ValueError("n_salidas debe ser 2 o 3.")
    n_parametros = N_PARAMETROS_V4 if n_salidas == 2 else N_PARAMETROS_V5
    with np.load(ruta) as datos:
        semillas = (
            expandir_poblacion_a_v4(datos["genomas"])
            if n_salidas == 2
            else expandir_poblacion_a_v5(datos["genomas"])
        )
    if semillas.shape != (100, n_parametros) or not np.isfinite(semillas).all():
        raise ValueError("Se requieren 100 genomas válidos para sembrar la población.")
    padres = semillas[rng.integers(len(semillas), size=len(semillas))]
    mutantes = padres + rng.normal(0.0, 0.05, size=padres.shape)
    return np.concatenate((semillas, mutantes))


def evaluar_poblacion_heats(
    poblacion: np.ndarray,
    *,
    semilla_generacion: int | np.random.SeedSequence,
    colisiones: bool,
    max_pasos: int = MAX_PASOS_HEAT,
    tam_heat: int = AUTOS_POR_HEAT,
    vueltas: np.ndarray | None = None,
    adelantamientos: np.ndarray | None = None,
    choques: np.ndarray | None = None,
    pista: Pista | None = None,
    clave_clima: str = "monaco",
    coef_a: float = ENGINE_DEFECTO.coef_a,
    coef_b: float = ENGINE_DEFECTO.coef_b,
    coef_c: float = ENGINE_DEFECTO.coef_c,
    coef_d: float = ENGINE_DEFECTO.coef_d,
    bonus_vuelta: float = ENGINE_DEFECTO.bonus_vuelta,
    n_oculta: int = ENGINE_DEFECTO.n_oculta,
    pits: dict | None = None,
    stall_pasos: int = ENGINE_DEFECTO.stall_pasos,
    stall_avance_min: float = ENGINE_DEFECTO.stall_avance_min,
    n_salidas: int = 2,
    progreso_heat: Callable[[int, int, float], None] | None = None,
) -> np.ndarray:
    """Evalúa la población en grupos de hasta tam_heat y devuelve las aptitudes en orden original.

    La semilla de generación permuta los índices y la parrilla. Los resets
    y el clima usan siempre la semilla 42 en pista (Mónaco si se omite).
    Clave_clima identifica la distribución meteorológica. Los coeficientes a,
    b, c y d pesan progreso, adelantamientos, victoria y choques, respectivamente.
    Bonus_vuelta da puntos por vuelta y los umbrales stall se expresan en
    pasos y metros. N_oculta y pits configuran la red y el muro. Cada heat dura hasta
    max_pasos y usa contactos entre autos solo si colisiones es True. Si se
    proporciona vueltas, escribe los conteos en ese arreglo, en orden original.
    Los arreglos opcionales adelantamientos y choques siguen el mismo patrón:
    si se proporcionan, reciben por auto las mejoras de puesto acumuladas y
    los contactos penalizados del heat, en orden original. progreso_heat, si
    se pasa, se llama tras cada heat con (número de heat, total de heats,
    segundos del heat); None no informa de nada.
    N_salidas es 2 (histórico) o 3 (pedales): con 3 las poblaciones se
    expanden a v5 (105) y la carrera construye un Coches de tres salidas
    por auto; con 2 el camino es exactamente el histórico.
    """
    if n_salidas not in (2, 3):
        raise ValueError("n_salidas debe ser 2 o 3.")
    if n_oculta == ENGINE_DEFECTO.n_oculta:
        poblacion = (
            expandir_poblacion_a_v4(poblacion)
            if n_salidas == 2
            else expandir_poblacion_a_v5(poblacion)
        )
    else:
        poblacion = np.asarray(poblacion, dtype=np.float64)
        # El ancho se cuenta con las salidas pedidas (2 o 3).
        if poblacion.ndim != 2 or poblacion.shape[1] != parametros_engine(n_oculta, n_salidas):
            raise ValueError("Los genomas deben corresponder al ancho oculto del heat.")
    if not len(poblacion) or max_pasos < 1 or not np.isfinite(poblacion).all():
        raise ValueError("Se requiere una población finita y un límite de pasos positivo.")
    if tam_heat < 1 or (vueltas is not None and vueltas.shape != (len(poblacion),)):
        raise ValueError("Tamaño de heat o arreglo de vueltas inválido.")
    for nombre, arreglo in (("adelantamientos", adelantamientos), ("choques", choques)):
        if arreglo is not None and arreglo.shape != (len(poblacion),):
            raise ValueError(f"Tamaño de heat o arreglo de {nombre} inválido.")
    orden = np.random.default_rng(semilla_generacion).permutation(len(poblacion))
    aptitudes = np.empty(len(poblacion), dtype=np.float64)
    pista = pista_monaco() if pista is None else pista
    clave_clima = normalizar_clave(clave_clima)
    total_heats = (len(orden) + tam_heat - 1) // tam_heat
    for numero_heat, inicio in enumerate(range(0, len(orden), tam_heat), start=1):
        indices = orden[inicio:inicio + tam_heat]
        t0_heat = time.perf_counter()
        carrera = Carrera(
            pista, poblacion[indices], max_pasos=max_pasos, semilla=42,
            clave_clima=clave_clima, semilla_clima=42, usar_flota=False,
            coef_a=coef_a, coef_b=coef_b, coef_c=coef_c, coef_d=coef_d,
            n_oculta=n_oculta, bonus_vuelta=bonus_vuelta, pits=pits,
            stall_pasos=stall_pasos, stall_avance_min=stall_avance_min,
            pits_activo=True, colisiones=colisiones,
        )
        while not carrera.terminada():
            carrera.paso()
        ganador = -1
        if coef_c:
            progreso = np.array([coche.s_total for coche in carrera.coches])
            ganador = np.lexsort((indices, -progreso))[0]
        for i, (indice, coche) in enumerate(zip(indices, carrera.coches)):
            if vueltas is not None:
                vueltas[indice] = coche.vueltas
            if adelantamientos is not None:
                adelantamientos[indice] = carrera.adelantamientos[i]
            if choques is not None:
                choques[indice] = coche.n_choques
            aptitud = (
                coef_a * coche.s_total + bonus_vuelta * coche.vueltas
                + coef_b * carrera.adelantamientos[i]
            )
            if i == ganador:
                aptitud += coef_c
            aptitudes[indice] = aptitud - coef_d * coche.n_choques
        if progreso_heat is not None:
            progreso_heat(numero_heat, total_heats, time.perf_counter() - t0_heat)
    return aptitudes


def entrenar_heats(
    poblacion: np.ndarray,
    cfg: ConfigEvolucion,
    rng: np.random.Generator,
    *,
    fase: int,
    semilla: int,
    inicio_fase: int,
    generacion_inicial: int,
    generaciones: int,
    dir_salida: Path,
    max_pasos: int = MAX_PASOS_HEAT,
    verbose: bool = False,
    n_salidas: int = 2,
) -> list[dict]:
    """Entrena una fase y devuelve sus estadísticas de aptitud por generación.

    La fase 1 usa fantasmas y la 2 activa contactos. Inicio_fase y
    generacion_inicial son índices globales desde cero. Generaciones es la
    duración planeada de la fase y determina su calendario de mutación.
    La población, el RNG y la configuración cfg se guardan tras cada
    generación en dir_salida para poder reanudar con la misma semilla y
    el mismo límite max_pasos. Con verbose se imprimen las estadísticas
    al guardar cada checkpoint. N_salidas es 2 (histórico) o 3 (pedales).
    """
    fin_fase = inicio_fase + generaciones
    if fase not in GENERACIONES_POR_FASE or not 0 <= inicio_fase <= generacion_inicial < fin_fase:
        raise ValueError("Fase o rango de generaciones inválido.")
    if n_salidas not in (2, 3):
        raise ValueError("n_salidas debe ser 2 o 3.")
    poblacion = (
        expandir_poblacion_a_v4(poblacion)
        if n_salidas == 2
        else expandir_poblacion_a_v5(poblacion)
    )
    if len(poblacion) != cfg.tam_poblacion:
        raise ValueError("El tamaño de la población debe coincidir con la configuración.")
    colisiones = fase == 2
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    historial = []
    for g in range(generacion_inicial, fin_fase):
        semilla_gen = np.random.SeedSequence([semilla, g])
        aptitudes = evaluar_poblacion_heats(
            poblacion, semilla_generacion=semilla_gen,
            colisiones=colisiones, max_pasos=max_pasos, n_salidas=n_salidas,
        )
        registro = {"generacion": g, **estadisticas_generacion(aptitudes)}
        historial.append(registro)
        poblacion = siguiente_generacion(
            poblacion, aptitudes, rng, cfg, g - inicio_fase, generaciones,
        )
        guardar_checkpoint(
            dir_salida / f"checkpoint-gen-{g + 1:03d}", poblacion, g + 1, rng,
            meta={
                "ambiente": "coches",
                "observacion_version": 4,
                "n_salidas": n_salidas,
                "semilla": semilla,
                "generacion": g + 1,
                "fase": fase,
                "inicio_fase": inicio_fase,
                "colisiones": colisiones,
            },
            config=cfg, total_generaciones=fin_fase, max_pasos=max_pasos,
        )
        if verbose:
            print("Gen {generacion}: max={max:.2f} media={media:.2f}".format(**registro),
                  flush=True)
    return historial
