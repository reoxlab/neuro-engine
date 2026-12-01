"""Sonda de selección v6: varias repeticiones largas para ordenar la escudería.

La sonda corta de la v5 (un solo heat de 6000 pasos, ~100 s) ordenaba por
una única aptitud y premiaba al que farmeaba adelantamientos en tráfico
cerrado: 25 puntos por rebase hacen que 43 rebases valgan 1075 puntos,
casi una vuelta completa (594.51 m de progreso + 500 de bonus). La sonda v6
corre cada genoma en varios heats largos de 18000 pasos (~300 s, unas 7
vueltas al ritmo del ganador oficial) con particiones distintas y ordena
primero por vueltas medias: un rebase de suerte no compensa una vuelta
menos. Los coeficientes se leen siempre de ``Hiperparametros``; este
módulo no define ninguno.
"""

from dataclasses import dataclass, field

import numpy as np

from .entrenamiento_heats import AUTOS_POR_HEAT, evaluar_poblacion_heats
from .hiperparametros import ENGINE_DEFECTO, Hiperparametros, HiperparametrosEngine

# Valores por defecto de la sonda v6: 3 heats de 18000 pasos (~300 s).
SONDA_V6_N_HEATS = 3
SONDA_V6_MAX_PASOS = 18000
SONDA_V6_TAM_HEAT = AUTOS_POR_HEAT
SONDA_V6_SEMILLA_BASE = 42
SONDA_V6_SEMILLA_EXPORTACION = 999


def _motor_de(hiperparametros: Hiperparametros | HiperparametrosEngine | None) -> HiperparametrosEngine:
    """Devuelve la sección de motor de hiperparametros o el defecto si es None.

    Acepta la configuración completa o solo su sección de motor, para que la
    sonda se pueda llamar con lo que el llamador ya tenga a mano. Si recibe
    otro tipo, lanza TypeError en lugar de inventar coeficientes.
    """
    if hiperparametros is None:
        return ENGINE_DEFECTO
    if isinstance(hiperparametros, Hiperparametros):
        return hiperparametros.engine
    if isinstance(hiperparametros, HiperparametrosEngine):
        return hiperparametros
    raise TypeError("hiperparametros debe ser Hiperparametros, HiperparametrosEngine o None.")


def orden_seleccion(
    vueltas_medias: np.ndarray,
    aptitud_media: np.ndarray,
    choques_medios: np.ndarray,
) -> np.ndarray:
    """Devuelve los índices de la población ordenados por la regla de selección v6.

    La regla es lexicográfica, en este orden: más vueltas medias primero;
    a igualdad de vueltas medias, mayor aptitud media; a igualdad de ambas,
    menos choques medios; y si todo empata, menor índice original, para que
    el orden sea total y determinista. Las vueltas mandan porque cada vuelta
    vale ~1095 puntos de aptitud (594.51 m de progreso + 500 de bonus) y un
    adelantamiento solo 25: ordenar solo por aptitud deja que una racha de
    rebases en un heat corto tape una vuelta entera de diferencia. Los
    choques solo desempatan: su peso en puntos ya está en la aptitud
    (coef_d por choque) y aquí no se redefine. Las entradas deben ser
    arreglos 1-D finitos: escalares, arreglos 2-D, NaN o infinitos se
    rechazan con ValueError en lugar de ordenar mal o fallar dentro de
    `lexsort`.
    """
    vueltas_medias = np.asarray(vueltas_medias, dtype=np.float64)
    aptitud_media = np.asarray(aptitud_media, dtype=np.float64)
    choques_medios = np.asarray(choques_medios, dtype=np.float64)
    for nombre, medias in (
        ("vueltas_medias", vueltas_medias),
        ("aptitud_media", aptitud_media),
        ("choques_medios", choques_medios),
    ):
        if medias.ndim != 1:
            raise ValueError(
                f"{nombre} debe ser un arreglo 1-D, no de {medias.ndim} dimensiones.")
        if not np.isfinite(medias).all():
            raise ValueError(f"{nombre} no puede contener NaN ni infinitos.")
    if not (len(vueltas_medias) == len(aptitud_media) == len(choques_medios)):
        raise ValueError("Las medias de vueltas, aptitud y choques deben tener igual longitud.")
    indices = np.arange(len(vueltas_medias))
    return np.lexsort((indices, choques_medios, -aptitud_media, -vueltas_medias))


@dataclass
class ResultadoSonda:
    """Resultado completo de una sonda de selección v6, en orden original.

    Las matrices por heat tienen forma ``(n_heats, n_genomas)`` y las medias
    forma ``(n_genomas,)``. ``orden`` lista los índices de mejor a peor según
    la regla de selección v6. ``es_finalista`` marca a quien completó al
    menos una vuelta en cada heat: nunca se quedó en cero por choque contra
    el muro o estancamiento al arrancar. ``semillas`` guarda la entropía de
    cada repetición para repetir la sonda bit a bit.
    """

    aptitudes: np.ndarray
    vueltas: np.ndarray
    adelantamientos: np.ndarray
    choques: np.ndarray
    aptitud_media: np.ndarray
    vueltas_medias: np.ndarray
    adelantamientos_medios: np.ndarray
    choques_medios: np.ndarray
    vueltas_minimas: np.ndarray
    es_finalista: np.ndarray
    orden: np.ndarray
    n_heats: int = SONDA_V6_N_HEATS
    max_pasos: int = SONDA_V6_MAX_PASOS
    tam_heat: int = SONDA_V6_TAM_HEAT
    semillas: list = field(default_factory=list)


def sondear_seleccion(
    poblacion: np.ndarray,
    *,
    n_heats: int = SONDA_V6_N_HEATS,
    max_pasos: int = SONDA_V6_MAX_PASOS,
    tam_heat: int = SONDA_V6_TAM_HEAT,
    semilla_base: int = SONDA_V6_SEMILLA_BASE,
    semilla_exportacion: int = SONDA_V6_SEMILLA_EXPORTACION,
    hiperparametros: Hiperparametros | HiperparametrosEngine | None = None,
    **ajustes_heat,
) -> ResultadoSonda:
    """Sondea la población en n_heats heats largos y devuelve su selección v6.

    Cada repetición permuta la población con ``SeedSequence([semilla_base,
    semilla_exportacion, repeticion])``, así que las particiones son
    distintas entre repeticiones pero fijas entre llamadas: la misma sonda
    da el mismo resultado bit a bit. Cada genoma corre una vez por
    repetición, con colisiones, pits activos y 120 kg, como el currículo.
    Los coeficientes a/b/c/d, el bonus por vuelta, el stall y el ancho
    oculto se toman de hiperparametros (por defecto, ENGINE_DEFECTO); los
    ajustes_heat restantes se pasan tal cual a evaluar_poblacion_heats.

    Args:
        poblacion: Genomas v4 de 98 parámetros, una fila por genoma.
        n_heats: Repeticiones por genoma; 3 por defecto en v6.
        max_pasos: Pasos por heat; 18000 por defecto (~300 s, unas 7 vueltas).
        tam_heat: Autos por heat; 20 por defecto, como la etapa C.
        semilla_base: Primera componente de la semilla de cada repetición.
        semilla_exportacion: Segunda componente; 999 hereda la de la v5.
        Ambas semillas deben ser enteros no negativos; cualquier otro valor
        se rechaza con ValueError antes de evaluar nada.
        hiperparametros: Configuración completa o solo motor; None usa el defecto.
        ajustes_heat: Opciones extra del evaluador (pista, clave_clima, pits).

    Returns:
        ResultadoSonda con las matrices por heat, las medias, el orden de
        selección v6 y el marcador de finalista de sonda.
    """
    if type(n_heats) is not int or n_heats < 1:
        raise ValueError("n_heats debe ser un entero positivo.")
    if type(max_pasos) is not int or max_pasos < 1:
        raise ValueError("max_pasos debe ser un entero positivo.")
    if type(tam_heat) is not int or tam_heat < 1:
        raise ValueError("tam_heat debe ser un entero positivo.")
    if type(semilla_base) is not int or semilla_base < 0:
        raise ValueError("semilla_base debe ser un entero no negativo.")
    if type(semilla_exportacion) is not int or semilla_exportacion < 0:
        raise ValueError("semilla_exportacion debe ser un entero no negativo.")
    poblacion = np.asarray(poblacion, dtype=np.float64)
    if poblacion.ndim != 2 or not len(poblacion) or not np.isfinite(poblacion).all():
        raise ValueError("Se requiere una población finita y no vacía.")
    motor = _motor_de(hiperparametros)
    n = len(poblacion)
    aptitudes = np.empty((n_heats, n), dtype=np.float64)
    vueltas = np.empty((n_heats, n), dtype=np.int64)
    adelantamientos = np.empty((n_heats, n), dtype=np.int64)
    choques = np.empty((n_heats, n), dtype=np.int64)
    semillas = []
    for repeticion in range(n_heats):
        semilla = np.random.SeedSequence([semilla_base, semilla_exportacion, repeticion])
        semillas.append(list(semilla.entropy))
        aptitudes[repeticion] = evaluar_poblacion_heats(
            poblacion, semilla_generacion=semilla, colisiones=True,
            max_pasos=max_pasos, tam_heat=tam_heat,
            vueltas=vueltas[repeticion], adelantamientos=adelantamientos[repeticion],
            choques=choques[repeticion],
            coef_a=motor.coef_a, coef_b=motor.coef_b, coef_c=motor.coef_c,
            coef_d=motor.coef_d, bonus_vuelta=motor.bonus_vuelta,
            n_oculta=motor.n_oculta, stall_pasos=motor.stall_pasos,
            stall_avance_min=motor.stall_avance_min, **ajustes_heat,
        )
    vueltas_medias = vueltas.mean(axis=0)
    aptitud_media = aptitudes.mean(axis=0)
    adelantamientos_medios = adelantamientos.mean(axis=0)
    choques_medios = choques.mean(axis=0)
    vueltas_minimas = vueltas.min(axis=0)
    es_finalista = vueltas_minimas >= 1
    orden = orden_seleccion(vueltas_medias, aptitud_media, choques_medios)
    return ResultadoSonda(
        aptitudes=aptitudes, vueltas=vueltas, adelantamientos=adelantamientos,
        choques=choques, aptitud_media=aptitud_media, vueltas_medias=vueltas_medias,
        adelantamientos_medios=adelantamientos_medios, choques_medios=choques_medios,
        vueltas_minimas=vueltas_minimas, es_finalista=es_finalista, orden=orden,
        n_heats=n_heats, max_pasos=max_pasos, tam_heat=tam_heat, semillas=semillas,
    )
