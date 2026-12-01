"""Física del clima para neuro-engine (paquete Clima v1).

Convierte la precipitación muestreada por :mod:`neuro_engine.clima_pistas`
(``precipitacion_mm_h`` / ``nieve_mm_h``) en efectos físicos sobre los
coches: pérdida de agarre (μ), ruido en los rayos sensores con lluvia y
pérdida de visibilidad (alcance de los rayos) con nieve. También convierte
la dirección predominante del viento (convención meteorológica) al vector
base del :class:`neuro_engine.viento.CampoViento`.

Fricción (μ)
------------
Decaimiento exponencial con piso, continuo en la magnitud de la
precipitación (referencia de Francisco 2026-11-30: lluvia típica → μ
~0.6–0.7, nieve → μ ~0.3–0.4):

    f_lluvia(p) = PISO_LLUVIA + (1 - PISO_LLUVIA) * exp(-K_LLUVIA * p)
    f_nieve(s)  = PISO_NIEVE  + (1 - PISO_NIEVE)  * exp(-K_NIEVE * s)
    f_clima(p, s) = min(f_lluvia(p), f_nieve(s))

con ``PISO_LLUVIA = 0.5``, ``K_LLUVIA = 0.4`` por (mm/h)⁻¹,
``PISO_NIEVE = 0.25`` y ``K_NIEVE = 1.0`` por (mm/h)⁻¹. En seco
(p = s = 0) ambos factores valen exactamente 1.0.

Calibración (valores exactos de estas constantes)
-------------------------------------------------
Lluvia (piso 0.5, K = 0.4):

    p (mm/h)    0     1     2     3     4     5    10    20
    f         1.000 0.835 0.725 0.651 0.601 0.568 0.509 0.500

Nieve (piso 0.25, K = 1.0):

    s (mm/h)    0     1    1.5    2    2.5    3     5
    f         1.000 0.526 0.417 0.351 0.312 0.287 0.255

Nota sobre las bandas de referencia: un decaimiento exponencial con piso
fijo NO puede mantener el factor dentro de [0.6, 0.7] en todo el intervalo
2–5 mm/h y a la vez bajar a 0.7 ya en 2 mm/h (bajar 0.3 en los primeros
2 mm/h y solo 0.1 más en los 3 siguientes exige un codo que la exponencial
no tiene; lo mismo vale para la nieve en 1–3 mm/h con piso 0.25). Por eso
la calibración se ancla en el CENTRO del rango típico: lluvia 3 mm/h →
0.65 (centro de 0.6–0.7) y nieve 2 mm/h → 0.35 (centro de 0.3–0.4); la
banda 0.6–0.7 se cumple en lluvia 2–4 mm/h (a 5 mm/h el factor es 0.57,
ya cerca del piso) y la banda 0.3–0.4 en nieve 1.5–2.5 mm/h. Si Francisco
quiere la banda estricta en todo el intervalo, la forma habría que
cambiarla (p. ej. racional con saturación), no solo la constante.

Combinación lluvia + nieve: se toma el MÍNIMO, no el producto. Si nieva,
la nieve manda (el producto 0.35 * 0.65 ≈ 0.23 quedaría por debajo del
piso de nieve y contaría dos veces el mismo agua). En seco el mínimo es
1.0.

Ruido de sensores con lluvia
----------------------------
``ruido_rayo(semilla, paso, indice_rayo, precipitacion_mm_h)`` es una
función hash pura (splitmix64, sin estado): el mismo
``(semilla, paso, indice_rayo)`` da siempre el mismo valor, así que el
ruido no depende del número de hilos ni del orden de evaluación y dos
episodios con la misma semilla reproducen la misma observación. Devuelve
un desplazamiento en metros, uniforme en ``[-A, A]`` con

    A = min(AMPLITUD_RUIDO_POR_MM_H * p, AMPLITUD_RUIDO_MAX)

``AMPLITUD_RUIDO_POR_MM_H = 0.3`` m por (mm/h) y ``AMPLITUD_RUIDO_MAX =
3.0`` m: a 2 mm/h el ruido es de ±0.6 m, a 5 mm/h de ±1.5 m y a partir de
10 mm/h se topa en ±3.0 m (frente a un ``r_max`` típico de 42 m en Mónaco,
~7 % como máximo). En seco (p = 0) el ruido es exactamente 0.0.

Visibilidad con nieve
---------------------
``factor_visibilidad(nieve_mm_h) = exp(-K_VISIBILIDAD * s)`` con
``K_VISIBILIDAD = 0.35`` por (mm/h)⁻¹: a 1 mm/h el alcance queda en 0.70,
a 2 mm/h en 0.50 y a 3 mm/h en 0.35. El alcance efectivo es
``max(r_max * factor, 2 * semiancho)`` (el piso lo aplica quien usa el
factor, no esta función): con 2× semiancho los rayos laterales siguen
viendo el muro aunque nieve fuerte. En seco el factor es 1.0.

Conversión de la dirección del viento
-------------------------------------
``viento_direccion_grados`` de :mod:`neuro_engine.clima_pistas` es la
dirección PREDOMINANTE *de la que viene* el viento (convención
meteorológica: 0 = norte, 90 = este, 180 = sur, 270 = oeste). El viento
sopla HACIA la dirección opuesta (θ + 180°), y en coordenadas matemáticas
(x = este, y = norte, ángulo desde +x antihorario) eso es

    (wx, wy) = magnitud * (-sin θ, -cos θ)

Comprobación: θ = 0 (viene del norte) → (0, -1): sopla hacia el sur.
θ = 90 (viene del este) → (-1, 0): sopla hacia el oeste. θ = 135
(Mónaco, viene del sureste) → (-0.707, +0.707): sopla hacia el noroeste.
"""

import math

import numpy as np
from numba import njit

#: Piso del factor de fricción con lluvia (adimensional).
PISO_LLUVIA: float = 0.5
#: Constante de decaimiento del factor de lluvia, por (mm/h)⁻¹.
K_LLUVIA: float = 0.4
#: Piso del factor de fricción con nieve (adimensional).
PISO_NIEVE: float = 0.25
#: Constante de decaimiento del factor de nieve, por (mm/h)⁻¹.
K_NIEVE: float = 1.0
#: Constante de decaimiento de la visibilidad con nieve, por (mm/h)⁻¹.
K_VISIBILIDAD: float = 0.35
#: Amplitud del ruido de rayo por mm/h de lluvia, en metros.
AMPLITUD_RUIDO_POR_MM_H: float = 0.3
#: Tope de la amplitud del ruido de rayo, en metros.
AMPLITUD_RUIDO_MAX: float = 3.0


@njit(cache=True)
def factor_mu_lluvia(precip_mm_h: float) -> float:
    """Factor de fricción μ con lluvia (1.0 en seco, piso 0.5).

    ``PISO_LLUVIA + (1 - PISO_LLUVIA) * exp(-K_LLUVIA * p)``; continuo y
    monótono decreciente en ``p``. Valores negativos se tratan como 0.
    """
    p = precip_mm_h if precip_mm_h > 0.0 else 0.0
    return PISO_LLUVIA + (1.0 - PISO_LLUVIA) * math.exp(-K_LLUVIA * p)


@njit(cache=True)
def factor_mu_nieve(nieve_mm_h: float) -> float:
    """Factor de fricción μ con nieve (1.0 en seco, piso 0.25).

    ``PISO_NIEVE + (1 - PISO_NIEVE) * exp(-K_NIEVE * s)``; continuo y
    monótono decreciente en ``s``. Valores negativos se tratan como 0.
    """
    s = nieve_mm_h if nieve_mm_h > 0.0 else 0.0
    return PISO_NIEVE + (1.0 - PISO_NIEVE) * math.exp(-K_NIEVE * s)


@njit(cache=True)
def factor_mu_clima(precip_mm_h: float, nieve_mm_h: float) -> float:
    """Factor de fricción μ combinado de lluvia y nieve.

    El mínimo de ambos factores, no el producto: si nieva, la nieve manda.
    En seco (0, 0) vale exactamente 1.0.
    """
    f_lluvia = factor_mu_lluvia(precip_mm_h)
    f_nieve = factor_mu_nieve(nieve_mm_h)
    return f_lluvia if f_lluvia < f_nieve else f_nieve


@njit(cache=True)
def factor_visibilidad(nieve_mm_h: float) -> float:
    """Factor multiplicativo del alcance de los rayos con nieve.

    ``exp(-K_VISIBILIDAD * s)``; 1.0 en seco y decreciente con la nieve.
    El piso (2× semiancho) lo aplica quien usa el factor al calcular el
    alcance efectivo: ``max(r_max * factor, 2 * semiancho)``.
    """
    s = nieve_mm_h if nieve_mm_h > 0.0 else 0.0
    return math.exp(-K_VISIBILIDAD * s)


@njit(cache=True)
def _splitmix64(x: np.uint64) -> np.uint64:
    """Mezclador splitmix64 (función hash de 64 bits, sin estado)."""
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def ruido_rayo(
    semilla: int, paso: int, indice_rayo: int, precipitacion_mm_h: float
) -> float:
    """Ruido del rayo ``indice_rayo`` en el ``paso`` dado, en metros.

    Función hash pura (splitmix64 sobre ``semilla``, ``paso`` e
    ``indice_rayo``): determinista, sin estado, independiente del número
    de hilos y del orden de evaluación. Devuelve un valor uniforme en
    ``[-A, A]`` con ``A = min(0.3 * precipitación, 3.0)`` m; en seco es
    exactamente 0.0.
    """
    p = precipitacion_mm_h if precipitacion_mm_h > 0.0 else 0.0
    amplitud = AMPLITUD_RUIDO_POR_MM_H * p
    if amplitud > AMPLITUD_RUIDO_MAX:
        amplitud = AMPLITUD_RUIDO_MAX
    if amplitud == 0.0:
        return 0.0
    h = _splitmix64(np.uint64(semilla))
    h = _splitmix64(h ^ (np.uint64(paso) + np.uint64(0x9E3779B97F4A7C15)))
    h = _splitmix64(
        h ^ (np.uint64(indice_rayo) + np.uint64(0x9E3779B97F4A7C15))
    )
    u01 = float(h >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return (2.0 * u01 - 1.0) * amplitud


def vector_viento_base(
    viento_m_s: float, direccion_grados: float
) -> tuple[float, float]:
    """Vector base del viento desde magnitud y dirección predominante.

    ``direccion_grados`` es la dirección *de la que viene* el viento
    (convención meteorológica: 0 = norte, 90 = este). El viento sopla
    HACIA ``dirección + 180°``; en coordenadas matemáticas (x = este,
    y = norte) eso es ``magnitud * (-sin θ, -cos θ)``.

    Args:
        viento_m_s: Magnitud del viento base en m/s.
        direccion_grados: Dirección predominante en grados (0–360).

    Returns:
        Tupla ``(wx, wy)`` en m/s.
    """
    theta = math.radians(float(direccion_grados))
    magnitud = float(viento_m_s)
    return (magnitud * -math.sin(theta), magnitud * -math.cos(theta))


def r_max_efectivo(
    r_max: float, semiancho: float, nieve_mm_h: float
) -> float:
    """Alcance efectivo de los rayos con nieve, con piso de 2× semiancho.

    ``max(r_max * factor_visibilidad(nieve), 2 * semiancho)``: el piso
    garantiza que los rayos laterales sigan viendo el muro aunque nieve
    fuerte. En seco devuelve ``r_max`` tal cual.
    """
    if float(nieve_mm_h) <= 0.0:
        # En seco devuelve r_max tal cual: el piso de 2*semiancho solo
        # tiene sentido con nieve (si r_max < 2*semiancho, devolver el
        # piso contradeciria el docstring).
        return float(r_max)
    alcance = float(r_max) * float(factor_visibilidad(float(nieve_mm_h)))
    piso = 2.0 * float(semiancho)
    return alcance if alcance > piso else piso
