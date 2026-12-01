"""Flota de coches: evaluación y pasos por lotes con Numba (``prange``).

El camino escalar (``Coches.observacion`` + ``red.forward`` + ``Coches.paso``
por auto, en Python) paga por paso y auto el coste de varias llamadas a
núcleos ``@njit`` pequeños (rayos, ``forward``, proyectar, colisión) más
toda la física en Python. Este módulo añade el camino por lotes al lado,
sin reescribir ``coches.py`` por dentro:

- :func:`rayos_lote_jit`: rayos de N autos en paralelo por sphere tracing
  (un ``prange`` sobre los autos; cada auto hace sus 7 rayos marchando
  sobre la SDF segura de la pista, con fallback a la intersección directa
  exacta cuando se agota el cap de pasos; ver ``neuro_engine.rayos``).
- :func:`viento_lote_jit`: campo de viento (fórmula de ráfagas + atenuación
  de túnel) para N autos en paralelo.
- :func:`paso_flota_jit`: un paso ``DT`` en lockstep para N autos
  (observación + red + física + proyección + colisión con muros), en
  paralelo. Lo usa ``Carrera`` (con las colisiones entre autos, que siguen
  en Python porque son por pares y necesitan sincronizar a toda la flota).
- :func:`evaluar_flota_jit`: N episodios completos en una sola llamada
  (``prange`` sobre los autos; cada auto corre su propio bucle de pasos
  hasta chocar, estancarse o agotar ``max_pasos``). Lo usa el entrenamiento:
  los episodios de una generación son independientes, así que una flota de
  N autos en lockstep equivale a N episodios secuenciales.

Estado SoA
-----------
El estado de la flota vive en arreglos paralelos (``float64``/``int64``/
``bool`` de longitud N, más ``hist_v`` de ``(N, max_pasos)`` para replicar
exacta la lógica de ``t_95`` del camino escalar). Los parámetros físicos,
de pista, de red y de viento — compartidos por toda la flota — viajan en
dos arreglos planos, ``pf`` (``float64``) y ``pi`` (``int64``), con los
índices documentados en :data:`PF` y :data:`PI`.

Equivalencia con el camino escalar
-----------------------------------
El kernel por auto (:func:`_paso_un_auto_jit`) replica ``Coches.paso`` y
``Coches.observacion`` paso a paso y en el mismo orden: fracción de
acelerador y freno por separado o inercia de primer orden en modo legacy,
arrastre por viento
relativo, rodadura sin combustible, tope de frenada ``μ·g``, giro con
``omega_lim`` y atenuación a baja velocidad, consumo y desgaste, integración
+ empuje lateral, ``t_95`` con historial, progreso monótono y vueltas,
estancamiento y colisión OBB con muros (vía ``proyectar_jit``,
``punto_en_jit`` y ``obb_choca_muros_jit``, que ya eran ``@njit``).
Los 7 rayos se calculan por sphere tracing (igual que
``Coches.observacion``): cada distancia difiere de la de la
intersección directa en <= 1e-9 m (máx medido 7.6e-13 m en 262500
rayos; la cota ~1.5 cm en Mónaco es solo la cota suelta sin
verificación local), y los rayos que caen al fallback directo son
exactos (los contadores van en
``Flota.st_pasos`` / ``Flota.st_fallbacks``; ver
:meth:`Flota.stats_sphere_tracing`).
El agarre es el mismo: ``mu_compuesto * (0.5 + 0.5*W) * factor_mu_clima``,
con ``factor_mu_clima`` precalculado en Python desde el clima de la
plantilla (``factor_mu_clima`` de :mod:`neuro_engine.clima`).
El daño por choques también es el mismo: el impacto contra un muro suma
``ΔD = k_dano·(m·|Δv|)/(m_base·v_max)`` con fuga de combustible y degrada
frenado, giro y ``v_max`` (réplica de ``Coches.registrar_dano``); el daño
de choques entre autos llega a la flota por sincronización desde
``Carrera`` (ver :meth:`Flota.sincronizar_desde_coches`).

Determinismo
------------
Cada auto escribe solo en su fila: no hay reducciones paralelas ni
escrituras cruzadas, así que el resultado es bit a bit idéntico con 1 hilo
y con N hilos. El ruido de lluvia es la misma función pura
``ruido_rayo(semilla, paso, rayo, precip)`` del camino escalar, con la
semilla mezclada en Python (``(semilla_episodio * 1000003 + semilla_ruido)
% 2**63``) para no depender de la aritmética entera del kernel.

Lo que NO se paraleliza (y por qué)
------------------------------------
- La proyección sobre la pista y la colisión OBB con muros SÍ están dentro
  del kernel (ya eran ``@njit``: ``proyectar_jit`` recorre los segmentos de
  la línea central y ``obb_choca_muros_jit`` la ventana de muros).
- Las colisiones ENTRE autos (OBB vs OBB por pares) quedan fuera: son
  O(N²) con estado compartido (el par en contacto) y con la regla de
  anti-reconteo de ``Carrera``; en ``Carrera`` se resuelven en Python
  después de cada paso por lotes, como antes. El daño que esos choques
  registran en los objetos ``Coches`` (``registrar_choque_entre_autos``:
  mitad de velocidad + daño + fuga de combustible) se copia a la flota
  en la sincronización ligera (``solo_choques=True``).
- La evolución en sí (selección, mutación, elitismo) es secuencial y
  barata; solo se paraleliza la evaluación de aptitudes.
- Los núcleos ``@njit`` ya liberan el GIL (``nogil=True`` es el
  comportamiento por defecto de Numba en nopython); el paralelismo aquí
  viene de ``prange``/``parallel=True``, no de soltar el GIL en Python.

AOT: no se usa (veredicto del trabajador de precompilación: ``cache=True``
+ warmup es la vía; el arranque en caliente es ~0.44 s).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import njit, prange

from .ambientes.coches import integrar_pedales
from .clima import r_max_efectivo, ruido_rayo
from .colisiones import obb_choca_muros_jit
from .hiperparametros import ENGINE_DEFECTO
from .pista import proyectar_jit, punto_en_jit
from .rayos import (
    EPS_SPHERE_TRACING,
    MAX_PASOS_SPHERE_TRACING,
    rayo_sphere_tracing_jit,
)
from .red import forward_jit

if TYPE_CHECKING:  # Solo para anotaciones; evita importar Coches en runtime.
    from .ambientes.coches import Coches

__all__ = [
    "Flota",
    "evaluar_poblacion_lote",
    "rayos_lote_jit",
    "viento_lote_jit",
    "paso_flota_jit",
    "evaluar_flota_jit",
]

# Penalización por choque entre autos en aptitud(): mismo valor que
# ``Coches.PENALIZACION_CHOQUE`` (se comprueba en tests/test_flota.py
# para que no diverjan). ``Flota`` no usa esta constante directamente:
# toma de la plantilla los coeficientes usados en el episodio.
_PENALIZACION_CHOQUE: float = ENGINE_DEFECTO.coef_d

#: Límite de memoria del historial de velocidades ``hist_v`` (N * max_pasos
#: elementos float64): 64 M ~= 512 MB.
_MAX_HIST_ELEMENTOS: int = 64_000_000

#: Índices del arreglo de parámetros flotantes ``pf`` (ver ``_params_flota``).
PF: dict[str, int] = {
    "DT": 0,
    "G": 1,
    "V_MAX": 2,
    "V_MIN": 3,
    "V_REV": 4,
    "OMEGA_MAX": 5,
    "A_LAT_MAX": 6,
    "TAU_ACEL": 7,
    "TAU_FRENO": 8,
    "V_GIRO_REF": 9,
    "K_ARRASTRE": 10,
    "FACTOR_VIENTO_LAT": 11,
    "VIENTO_REF": 12,
    "F_MAX": 13,
    "M_BASE": 14,
    "C0": 15,
    "C1": 16,
    "C2": 17,
    "K_RODADURA": 18,
    "K_DESGASTE": 19,
    "K_COMP": 20,
    "MU_COMPUESTO": 21,
    "FACTOR_MU_CLIMA": 22,
    "PRECIP": 23,
    "NIEVE": 24,
    "R_EF": 25,
    "SEMIANCHO": 26,
    "LONGITUD": 27,
    "STALL_AVANCE_MIN": 28,
    "TUNEL_INI": 29,
    "TUNEL_FIN": 30,
    "FACTOR_TUNEL": 31,
    "HL": 32,
    "HW": 33,
    "SDF_MARGEN": 34,
    "K_DANO": 35,
    "K_FUGA": 36,
    "D_UMBRAL_RETIRO": 37,
    "D_DEGRADA_FRENO": 38,
    "D_DEGRADA_GIRO": 39,
    "D_DEGRADA_VMAX": 40,
    "FACTOR_FRENO_MAX": 41,
}

#: Índices del arreglo de parámetros enteros ``pi`` (ver ``_params_flota``).
PI: dict[str, int] = {
    "STALL_PASOS": 0,
    "MAX_PASOS": 1,
    "VENTANA": 2,
    "N_ENTRADAS": 3,
    "N_SEG_MURO": 4,
    "TIENE_VIENTO": 5,
    "TIENE_TUNEL": 6,
    "REVERSA": 7,
    "VIENTO_EN_OBS": 8,
    "COMBUSTIBLE_EN_OBS": 9,
    "PITS_ACTIVO": 10,
    "TRAFICO_EN_OBS": 11,
}



# Constantes escalares con los mismos índices (los núcleos @njit no
# pueden leer los dicts PF/PI como globales; los enteros sí se tipan).
_PF_DT = 0
_PF_G = 1
_PF_V_MAX = 2
_PF_V_MIN = 3
_PF_V_REV = 4
_PF_OMEGA_MAX = 5
_PF_A_LAT_MAX = 6
_PF_TAU_ACEL = 7
_PF_TAU_FRENO = 8
_PF_V_GIRO_REF = 9
_PF_K_ARRASTRE = 10
_PF_FACTOR_VIENTO_LAT = 11
_PF_VIENTO_REF = 12
_PF_F_MAX = 13
_PF_M_BASE = 14
_PF_C0 = 15
_PF_C1 = 16
_PF_C2 = 17
_PF_K_RODADURA = 18
_PF_K_DESGASTE = 19
_PF_K_COMP = 20
_PF_MU_COMPUESTO = 21
_PF_FACTOR_MU_CLIMA = 22
_PF_PRECIP = 23
_PF_NIEVE = 24
_PF_R_EF = 25
_PF_SEMIANCHO = 26
_PF_LONGITUD = 27
_PF_STALL_AVANCE_MIN = 28
_PF_TUNEL_INI = 29
_PF_TUNEL_FIN = 30
_PF_FACTOR_TUNEL = 31
_PF_HL = 32
_PF_HW = 33
_PF_SDF_MARGEN = 34
_PF_K_DANO = 35
_PF_K_FUGA = 36
_PF_D_UMBRAL_RETIRO = 37
_PF_D_DEGRADA_FRENO = 38
_PF_D_DEGRADA_GIRO = 39
_PF_D_DEGRADA_VMAX = 40
_PF_FACTOR_FRENO_MAX = 41
_PI_STALL_PASOS = 0
_PI_MAX_PASOS = 1
_PI_VENTANA = 2
_PI_N_ENTRADAS = 3
_PI_N_SEG_MURO = 4
_PI_TIENE_VIENTO = 5
_PI_TIENE_TUNEL = 6
_PI_REVERSA = 7
_PI_VIENTO_EN_OBS = 8
_PI_COMBUSTIBLE_EN_OBS = 9
_PI_PITS_ACTIVO = 10
_PI_TRAFICO_EN_OBS = 11

_N_PF: int = len(PF)
_N_PI: int = len(PI)


# ---------------------------------------------------------------------------
# Núcleos njit
# ---------------------------------------------------------------------------


@njit(cache=True)
def _viento_en_jit(
    x: float,
    y: float,
    t: float,
    s: float,
    base: np.ndarray,
    amp: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    om: np.ndarray,
    fase: np.ndarray,
    dir_: np.ndarray,
    tunel_ini: float,
    tunel_fin: float,
    factor_tunel: float,
    tiene_tunel: int,
) -> tuple[float, float]:
    """Viento ``(wx, wy)`` como ``CampoViento.viento_en_con_s`` (sin objetos).

    Suma base + ráfagas ``A·sin(kx·x + ky·y − ω·t + φ)`` en la dirección de
    cada ráfaga, y multiplica por ``factor_tunel`` si ``s`` cae en el
    intervalo del túnel.
    """
    wx = base[0]
    wy = base[1]
    for k in range(amp.shape[0]):
        f = kx[k] * x + ky[k] * y - om[k] * t + fase[k]
        ap = amp[k] * math.sin(f)
        wx += ap * math.cos(dir_[k])
        wy += ap * math.sin(dir_[k])
    if tiene_tunel == 1 and tunel_ini <= s < tunel_fin:
        wx *= factor_tunel
        wy *= factor_tunel
    return wx, wy


@njit(cache=True, parallel=True)
def rayos_lote_jit(
    xs: np.ndarray,
    ys: np.ndarray,
    rumbos: np.ndarray,
    angulos_rayos: np.ndarray,
    centro: np.ndarray,
    margen: float,
    segmentos: np.ndarray,
    r_max: float,
    distancias: np.ndarray,
    pasos_out: np.ndarray,
    fallbacks_out: np.ndarray,
) -> None:
    """Rayos de N autos en paralelo por sphere tracing.

    Equivale a llamar ``rayos_sphere_tracing`` una vez por auto (mismo
    truncado a ``r_max``; cada distancia difiere de la de la
    intersección directa en <= 1e-9 m, máx medido 7.6e-13 m en 262500
    rayos; la cota ~1.5 cm en Mónaco es solo la cota suelta sin
    verificación local).

    Args:
        xs: Coordenadas X de los N autos.
        ys: Coordenadas Y de los N autos.
        rumbos: Rumbo de cada auto en radianes.
        angulos_rayos: Ángulos relativos de los rayos en radianes.
        centro: Arreglo ``(n, 2)`` con la línea central de la pista.
        margen: ``Pista.sdf_margen`` en metros.
        segmentos: Arreglo ``(m, 4)`` con los muros ``(x1, y1, x2, y2)``.
        r_max: Alcance máximo de detección.
        distancias: Salida ``(N, n_rayos)`` con la distancia de impacto
            por auto y rayo, truncada a ``r_max``.
        pasos_out: Salida ``(N, n_rayos)`` int64 con los pasos de marcha
            de cada rayo.
        fallbacks_out: Salida ``(N, n_rayos)`` int64 con el fallback (0/1)
            a intersección directa de cada rayo.

    Returns:
        Nada; los resultados se escriben en ``distancias``,
        ``pasos_out`` y ``fallbacks_out``.
    """
    n = xs.shape[0]
    n_rayos = angulos_rayos.shape[0]
    for i in prange(n):
        for r in range(n_rayos):
            ang = rumbos[i] + angulos_rayos[r]
            t, n_pasos, fb = rayo_sphere_tracing_jit(
                xs[i],
                ys[i],
                math.cos(ang),
                math.sin(ang),
                centro,
                margen,
                segmentos,
                r_max,
                EPS_SPHERE_TRACING,
                MAX_PASOS_SPHERE_TRACING,
            )
            distancias[i, r] = t
            pasos_out[i, r] = n_pasos
            fallbacks_out[i, r] = 1 if fb else 0


@njit(cache=True, parallel=True)
def viento_lote_jit(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    ss: np.ndarray,
    base: np.ndarray,
    amp: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    om: np.ndarray,
    fase: np.ndarray,
    dir_: np.ndarray,
    tunel_ini: float,
    tunel_fin: float,
    factor_tunel: float,
    tiene_tunel: int,
    salida: np.ndarray,
) -> None:
    """Viento para N autos en paralelo; ``salida`` es ``(N, 2)``.

    Equivale a ``CampoViento.viento_en_con_s(x, y, t, s)`` por auto.
    """
    n = xs.shape[0]
    for i in prange(n):
        wx, wy = _viento_en_jit(
            xs[i],
            ys[i],
            ts[i],
            ss[i],
            base,
            amp,
            kx,
            ky,
            om,
            fase,
            dir_,
            tunel_ini,
            tunel_fin,
            factor_tunel,
            tiene_tunel,
        )
        salida[i, 0] = wx
        salida[i, 1] = wy


@njit(cache=True)
def _paso_un_auto_jit(
    i: int,
    x: np.ndarray,
    y: np.ndarray,
    rumbo: np.ndarray,
    v: np.ndarray,
    s_total: np.ndarray,
    s_max: np.ndarray,
    s_ultimo: np.ndarray,
    v_max_alc: np.ndarray,
    t_95: np.ndarray,
    t_frenada: np.ndarray,
    combustible: np.ndarray,
    desgaste: np.ndarray,
    viento_x: np.ndarray,
    viento_y: np.ndarray,
    vueltas: np.ndarray,
    pasos: np.ndarray,
    pasos_sin_avance: np.ndarray,
    idx_95: np.ndarray,
    n_choques: np.ndarray,
    t_95_set: np.ndarray,
    t_frenada_set: np.ndarray,
    chocado: np.ndarray,
    estancado: np.ndarray,
    dano: np.ndarray,
    retirado: np.ndarray,
    hist_v: np.ndarray,
    obs_out: np.ndarray,
    salida_out: np.ndarray,
    genomas: np.ndarray,
    semilla_ruido_ep: np.ndarray,
    angulos_rayos: np.ndarray,
    centro: np.ndarray,
    acumulado: np.ndarray,
    muros: np.ndarray,
    capas_arr: np.ndarray,
    offsets_arr: np.ndarray,
    activaciones_arr: np.ndarray,
    viento_base: np.ndarray,
    viento_amp: np.ndarray,
    viento_kx: np.ndarray,
    viento_ky: np.ndarray,
    viento_om: np.ndarray,
    viento_fase: np.ndarray,
    viento_dir: np.ndarray,
    pf: np.ndarray,
    pi: np.ndarray,
    st_pasos: np.ndarray,
    st_fallbacks: np.ndarray,
    trafico: np.ndarray | None = None,
) -> None:
    """Un paso completo de un auto: observación + red + física + pista.

    Réplica exacta (mismo orden, mismas fórmulas) de
    ``Coches.observacion`` + ``Coches.accion_desde_salida`` +
    ``Coches.paso`` para el auto ``i``. Escribe la observación en
    ``obs_out[i]`` y la salida de red en ``salida_out[i]``. Los 7 rayos
    se calculan por sphere tracing (ver ``rayo_sphere_tracing_jit``) y
    los pasos de marcha / fallbacks se acumulan en ``st_pasos[i]`` y
    ``st_fallbacks[i]``. El argumento opcional ``trafico`` contiene las
    dos entradas normalizadas y la condición de congelar el stall por auto.
    El daño por impacto contra muro se acumula en
    ``dano[i]`` (réplica de ``Coches.registrar_dano``) y degrada frenado,
    giro y ``v_max`` como en el camino escalar; con ``D >= 1.0`` el auto
    queda retirado y no se mueve más.
    """
    # Retirado (D >= 1.0): el auto no se mueve más (como en Coches.paso).
    if retirado[i]:
        return
    dt = pf[_PF_DT]
    g_grav = pf[_PF_G]
    v_max = pf[_PF_V_MAX]
    v_min = pf[_PF_V_MIN]
    v_rev = pf[_PF_V_REV]
    omega_max = pf[_PF_OMEGA_MAX]
    a_lat_max = pf[_PF_A_LAT_MAX]
    tau_acel = pf[_PF_TAU_ACEL]
    tau_freno = pf[_PF_TAU_FRENO]
    factor_freno_max = pf[_PF_FACTOR_FRENO_MAX]
    v_giro_ref = pf[_PF_V_GIRO_REF]
    k_arrastre = pf[_PF_K_ARRASTRE]
    factor_viento_lat = pf[_PF_FACTOR_VIENTO_LAT]
    viento_ref = pf[_PF_VIENTO_REF]
    f_max = pf[_PF_F_MAX]
    m_base = pf[_PF_M_BASE]
    c0 = pf[_PF_C0]
    c1 = pf[_PF_C1]
    c2 = pf[_PF_C2]
    k_rodadura = pf[_PF_K_RODADURA]
    k_desgaste = pf[_PF_K_DESGASTE]
    k_comp = pf[_PF_K_COMP]
    mu_compuesto = pf[_PF_MU_COMPUESTO]
    factor_mu_clima = pf[_PF_FACTOR_MU_CLIMA]
    precip = pf[_PF_PRECIP]
    r_ef = pf[_PF_R_EF]
    semiancho = pf[_PF_SEMIANCHO]
    longitud = pf[_PF_LONGITUD]
    stall_avance_min = pf[_PF_STALL_AVANCE_MIN]
    tunel_ini = pf[_PF_TUNEL_INI]
    tunel_fin = pf[_PF_TUNEL_FIN]
    factor_tunel = pf[_PF_FACTOR_TUNEL]
    hl = pf[_PF_HL]
    hw = pf[_PF_HW]
    stall_pasos = pi[_PI_STALL_PASOS]
    max_pasos = pi[_PI_MAX_PASOS]
    ventana = pi[_PI_VENTANA]
    n_seg_muro = pi[_PI_N_SEG_MURO]
    tiene_viento = pi[_PI_TIENE_VIENTO]
    tiene_tunel = pi[_PI_TIENE_TUNEL]
    reversa = pi[_PI_REVERSA]
    viento_en_obs = pi[_PI_VIENTO_EN_OBS]
    combustible_en_obs = pi[_PI_COMBUSTIBLE_EN_OBS]
    k_dano = pf[_PF_K_DANO]
    k_fuga = pf[_PF_K_FUGA]
    d_umbral_retiro = pf[_PF_D_UMBRAL_RETIRO]
    d_degrada_freno = pf[_PF_D_DEGRADA_FRENO]
    d_degrada_giro = pf[_PF_D_DEGRADA_GIRO]
    d_degrada_vmax = pf[_PF_D_DEGRADA_VMAX]
    pits_activo = pi[_PI_PITS_ACTIVO]

    p = pasos[i]  # pasos antes del paso (como en el camino escalar)
    t_viento = p * dt

    # --- Viento actual (se usa en observación y en física; mismo t y s). ---
    if tiene_viento == 1:
        wx, wy = _viento_en_jit(
            x[i],
            y[i],
            t_viento,
            s_ultimo[i],
            viento_base,
            viento_amp,
            viento_kx,
            viento_ky,
            viento_om,
            viento_fase,
            viento_dir,
            tunel_ini,
            tunel_fin,
            factor_tunel,
            tiene_tunel,
        )
    else:
        wx = 0.0
        wy = 0.0
    viento_x[i] = wx
    viento_y[i] = wy

    # --- Observación: 7 rayos por sphere tracing (+ ruido de lluvia). ---
    n_rayos = angulos_rayos.shape[0]
    margen = pf[_PF_SDF_MARGEN]
    for r in range(n_rayos):
        ang = rumbo[i] + angulos_rayos[r]
        d_min, n_pasos, fb = rayo_sphere_tracing_jit(
            x[i],
            y[i],
            math.cos(ang),
            math.sin(ang),
            centro,
            margen,
            muros,
            r_ef,
            EPS_SPHERE_TRACING,
            MAX_PASOS_SPHERE_TRACING,
        )
        st_pasos[i] += n_pasos
        if fb:
            st_fallbacks[i] += 1
        if precip > 0.0:
            d_ruido = d_min + ruido_rayo(semilla_ruido_ep[i], p, r, precip)
            if d_ruido < 0.0:
                d_ruido = 0.0
            elif d_ruido > r_ef:
                d_ruido = r_ef
            d_min = d_ruido
        d_norm = d_min / r_ef
        if d_norm < 0.0:
            d_norm = 0.0
        elif d_norm > 1.0:
            d_norm = 1.0
        obs_out[i, r] = d_norm
    ux = math.cos(rumbo[i])
    uy = math.sin(rumbo[i])
    nx = -uy
    ny = ux
    if viento_en_obs == 1:
        v_norm = (v[i] - v_rev) / (v_max - v_rev)
        if v_norm < 0.0:
            v_norm = 0.0
        elif v_norm > 1.0:
            v_norm = 1.0
        obs_out[i, 7] = v_norm
        w_long = wx * ux + wy * uy
        w_lat = wx * nx + wy * ny
        o_long = (w_long / viento_ref + 1.0) / 2.0
        if o_long < 0.0:
            o_long = 0.0
        elif o_long > 1.0:
            o_long = 1.0
        obs_out[i, 8] = o_long
        o_lat = (w_lat / viento_ref + 1.0) / 2.0
        if o_lat < 0.0:
            o_lat = 0.0
        elif o_lat > 1.0:
            o_lat = 1.0
        obs_out[i, 9] = o_lat
        if combustible_en_obs == 1:
            frac_f = combustible[i] / f_max if f_max > 0.0 else 0.0
            if frac_f < 0.0:
                frac_f = 0.0
            elif frac_f > 1.0:
                frac_f = 1.0
            obs_out[i, 10] = frac_f
    else:
        v_norm = v[i] / v_max
        if v_norm < 0.0:
            v_norm = 0.0
        elif v_norm > 1.0:
            v_norm = 1.0
        obs_out[i, 7] = v_norm
        if combustible_en_obs == 1:
            frac_f = combustible[i] / f_max if f_max > 0.0 else 0.0
            if frac_f < 0.0:
                frac_f = 0.0
            elif frac_f > 1.0:
                frac_f = 1.0
            obs_out[i, 8] = frac_f
    if pi[_PI_TRAFICO_EN_OBS]:
        obs_out[i, 11] = 1.0 if trafico is None else trafico[i, 0]
        obs_out[i, 12] = 1.0 if trafico is None else trafico[i, 1]

    # --- Red + acción (tanh en dirección y función logística en los mandos). ---
    salida = forward_jit(
        genomas[i], obs_out[i], capas_arr, offsets_arr, activaciones_arr
    )
    salida_out[i, 0] = salida[0]
    salida_out[i, 1] = salida[1]
    steer = math.tanh(salida[0])
    z1 = salida[1]
    if z1 >= 0.0:
        sig = 1.0 / (1.0 + math.exp(-z1))
    else:
        ez = math.exp(z1)
        sig = ez / (1.0 + ez)
    pedales = salida.shape[0] == 3
    if pedales:
        salida_out[i, 2] = salida[2]

    # --- Física (mismo orden que Coches.paso). ---
    v_antes = v[i]
    m = m_base + combustible[i]
    factor_masa = m / m_base if m_base > 0.0 else 1.0
    mu_ef = mu_compuesto * (0.5 + 0.5 * desgaste[i]) * factor_mu_clima
    # Degradación por daño (D en [0, 1]): igual que en Coches.paso.
    mu_freno_ef = mu_ef * (1.0 - d_degrada_freno * dano[i])
    omega_max_ef = omega_max * (1.0 - d_degrada_giro * dano[i])
    v_max_ef = v_max * (1.0 - d_degrada_vmax * dano[i])

    sin_combustible = combustible[i] <= 0.0
    if pedales:
        u = 0.0 if sin_combustible else sig
        z2 = salida[2]
        if z2 >= 0.0:
            b = 1.0 / (1.0 + math.exp(-z2))
        else:
            ez = math.exp(z2)
            b = ez / (1.0 + ez)
        # m1: en reversa forzada integrar_pedales ignora u, así que tampoco
        # se cobra c1 por el acelerador en el consumo de abajo.
        if reversa == 1 and not sin_combustible and b >= 0.99 and v_antes <= 0.1:
            u = 0.0
        v_nueva = integrar_pedales(
            v_antes, u, b, dt,
            v_max / (tau_acel * factor_masa),
            # M3: el freno lo da FACTOR_FRENO_MAX * G, no tau_freno.
            factor_freno_max * g_grav / factor_masa,
            mu_freno_ef * g_grav,
            reversa == 1 and not sin_combustible,
        )
        frenando = False
    else:
        # m4: v_target solo existe en el camino legacy (antes se calculaba
        # también con pedales, donde no se usa).
        if reversa == 1:
            v_target = v_rev + sig * (v_max - v_rev)
        else:
            v_target = v_min + sig * (v_max - v_min)
        if reversa == 1:
            if v_target > 0.0:
                u = v_target / v_max if v_max > 0.0 else 0.0
                if u < 0.0:
                    u = 0.0
                elif u > 1.0:
                    u = 1.0
            elif v_target < 0.0:
                abs_rev = -v_rev
                u = -v_target / abs_rev if abs_rev > 0.0 else 0.0
                if u < 0.0:
                    u = 0.0
                elif u > 1.0:
                    u = 1.0
            else:
                u = 0.0
        else:
            rango = v_max - v_min
            u = (v_target - v_min) / rango if rango > 0.0 else 0.0
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0

        if sin_combustible:
            u = 0.0
            v_target = v_antes

        # 1. Inercia longitudinal de primer orden escalada por masa.
        # Frenar es reducir |v| (igual que en Coches.paso): con v_antes < 0,
        # acelerar hacia atras NO es frenar y frenar desde reversa SI lo es.
        frenando = (v_antes > 0.0 and v_target < v_antes) or (
            v_antes < 0.0 and v_target > v_antes
        )
        tau_base = tau_freno if frenando else tau_acel
        tau_ef = tau_base * factor_masa
        v_nueva = v_antes + (v_target - v_antes) * (1.0 - math.exp(-dt / tau_ef))

    # 1b. Arrastre por viento relativo + empuje lateral.
    v_arrastre = v_antes if pedales else v_nueva
    v_rel_x = v_arrastre * ux - wx
    v_rel_y = v_arrastre * uy - wy
    mod_v_rel = math.hypot(v_rel_x, v_rel_y)
    v_rel_long = v_rel_x * ux + v_rel_y * uy
    permite_reversa = reversa == 1 and (not pedales or v_antes < 0.0 or v_nueva < 0.0)
    piso_v = v_rev if permite_reversa else 0.0
    v_nueva += -k_arrastre * mod_v_rel * v_rel_long * dt
    if not pedales:
        v_nueva = min(v_max_ef, max(piso_v, v_nueva))
    w_lat = wx * nx + wy * ny

    # 1c. Rodadura extra solo sin combustible.
    if sin_combustible and v_nueva != 0.0:
        dv_rod = k_rodadura * g_grav * dt
        if abs(v_nueva) <= dv_rod:
            v_nueva = 0.0
        elif v_nueva > 0.0:
            v_nueva -= dv_rod
        else:
            v_nueva += dv_rod

    if pedales:
        v_nueva = min(v_max_ef, max(piso_v, v_nueva))

    # Tope de frenada sobre la velocidad final, en ambos sentidos
    # (hacia adelante y desde reversa, igual que en Coches.paso).
    if frenando:
        max_dv_freno = mu_freno_ef * g_grav * dt
        if v_antes > 0.0 and v_antes - v_nueva > max_dv_freno:
            v_nueva = v_antes - max_dv_freno
        elif v_antes < 0.0 and v_nueva - v_antes > max_dv_freno:
            v_nueva = v_antes + max_dv_freno

    delta_v_real = v_nueva - v_antes

    # 2. Límite de adherencia lateral y atenuación a baja velocidad.
    denom_v = abs(v_nueva) if abs(v_nueva) > 1e-6 else 1e-6
    omega_lim = omega_max_ef
    omega_por_mu = (a_lat_max * mu_ef) / denom_v
    if omega_por_mu < omega_lim:
        omega_lim = omega_por_mu
    factor_baja_vel = abs(v_nueva) / v_giro_ref
    if factor_baja_vel > 1.0:
        factor_baja_vel = 1.0
    signo_giro = -1.0 if (reversa == 1 and v_nueva < 0.0) else 1.0
    theta_dot = steer * omega_lim * factor_baja_vel * signo_giro
    rumbo_nuevo = rumbo[i] + theta_dot * dt

    # 2b. Consumo de combustible y desgaste de llantas.
    if pedales:
        mod_v_rel = math.hypot(v_nueva * ux - wx, v_nueva * uy - wy)
    # M1: c0 y c1 escalan con la masa también con pedales (igual que en
    # Coches.paso); el 1.0 anterior era un cambio silencioso sin justificar.
    df_dt = c0 * factor_masa + c1 * u * factor_masa + c2 * (mod_v_rel * mod_v_rel)
    combustible_nuevo = combustible[i] - df_dt * dt
    if combustible_nuevo < 0.0:
        combustible_nuevo = 0.0
    a_lat_real = abs(v_nueva * theta_dot)
    a_lon_real = abs(delta_v_real) / dt
    dw_dt = k_desgaste * factor_masa * k_comp * (a_lat_real + a_lon_real) / g_grav
    desgaste_nuevo = desgaste[i] - dw_dt * dt
    if desgaste_nuevo < 0.0:
        desgaste_nuevo = 0.0

    # 3. Integración cinemática + empuje lateral del viento.
    x[i] += v_nueva * math.cos(rumbo_nuevo) * dt
    y[i] += v_nueva * math.sin(rumbo_nuevo) * dt
    x[i] += factor_viento_lat * w_lat * nx * dt
    y[i] += factor_viento_lat * w_lat * ny * dt
    rumbo[i] = rumbo_nuevo
    v[i] = v_nueva
    combustible[i] = combustible_nuevo
    desgaste[i] = desgaste_nuevo
    pasos[i] = p + 1

    t_actual = pasos[i] * dt

    # 4. Velocidad máxima y primer instante al 95 % (con historial exacto).
    hist_v[i, p] = v_nueva
    if v_nueva > v_max_alc[i]:
        v_max_alc[i] = v_nueva
        umbral_95 = 0.95 * v_max_alc[i]
        while idx_95[i] < p and hist_v[i, idx_95[i]] < umbral_95:
            idx_95[i] += 1
        t_95[i] = (idx_95[i] + 1) * dt
        t_95_set[i] = True
    else:
        if (not t_95_set[i]) and v_nueva >= 0.95 * v_max_alc[i]:
            t_95[i] = t_actual
            t_95_set[i] = True

    # 5. Progreso monótono y detección de cruce de meta.
    s, lateral, idx_proy = proyectar_jit(x[i], y[i], centro, acumulado)
    _, _, tangente = punto_en_jit(s, centro, acumulado)
    alineado = math.cos(rumbo[i] - tangente) > 0.0
    # Ventana de meta y paso maximo relativos a la pista (igual que
    # en Coches.paso); la vuelta solo cuenta si ya se avanzo mas de
    # media pista (parrilla detras de la linea).
    ventana_meta = 20.0
    if 0.25 * longitud < ventana_meta:
        ventana_meta = 0.25 * longitud
    paso_max = 5.0
    if 2.0 * v_max * dt > paso_max:
        paso_max = 2.0 * v_max * dt
    if (
        alineado
        and 0.0 < s - s_ultimo[i] <= paso_max
        and not (s_ultimo[i] < ventana_meta and s > longitud - ventana_meta)
    ):
        s_total[i] += s - s_ultimo[i]
        s_ultimo[i] = s
    elif (
        alineado
        and s < s_ultimo[i] - 1.0
        and s < ventana_meta
        and s_ultimo[i] > longitud - ventana_meta
    ):
        if s_total[i] > 0.5 * longitud:
            vueltas[i] += 1
        s_total[i] += (longitud - s_ultimo[i]) + s
        s_ultimo[i] = s

    # 6. Estancamiento (avance neto hacia adelante).
    if s_total[i] - s_max[i] < stall_avance_min:
        if trafico is None or trafico[i, 2] == 0.0:
            pasos_sin_avance[i] += 1
    else:
        s_max[i] = s_total[i]
        pasos_sin_avance[i] = 0
    if pasos_sin_avance[i] >= stall_pasos:
        estancado[i] = True

    # 7. Colisión con los muros (OBB; el centro fuera es choque directo).
    # Daño por el impacto, igual que en Coches.paso: solo en el primer
    # choque (el episodio termina igualmente por chocado).
    if abs(lateral) > semiancho or obb_choca_muros_jit(
        x[i],
        y[i],
        math.cos(rumbo[i]),
        math.sin(rumbo[i]),
        hl,
        hw,
        muros,
        n_seg_muro,
        idx_proy,
        ventana,
    ):
        if not chocado[i] and pits_activo == 1 and not retirado[i]:
            # Réplica de Coches.registrar_dano(abs(v)): ΔD proporcional
            # al momento transferido m·|Δv|, con fuga de combustible;
            # D >= 1.0 retira el auto (v = 0.0).
            delta_v_choque = v[i] if v[i] >= 0.0 else -v[i]
            if delta_v_choque > 0.0:
                m_choque = m_base + combustible[i]
                denom_dano = m_base * v_max
                if denom_dano > 0.0:
                    d_dano = k_dano * (m_choque * delta_v_choque) / denom_dano
                else:
                    d_dano = 0.0
                if d_dano > 1.0 - dano[i]:
                    d_dano = 1.0 - dano[i]
                if d_dano > 0.0:
                    dano[i] = dano[i] + d_dano
                    if dano[i] > 1.0:
                        dano[i] = 1.0
                    combustible[i] = (
                        combustible[i] - k_fuga * d_dano * combustible[i]
                    )
                    if combustible[i] < 0.0:
                        combustible[i] = 0.0
                    if dano[i] >= d_umbral_retiro:
                        retirado[i] = True
                        v[i] = 0.0
        chocado[i] = True

    # 8. Tiempo de frenada tras alcanzar velocidad significativa.
    # Se lee v[i] (0.0 si §7 retiró el auto), no v_nueva: igual que
    # Coches.paso, que lee self.v tras el choque de muro.
    if (
        t_95_set[i]
        and v_max_alc[i] >= 1.0
        and v_max_alc[i] >= 0.5 * v_max
        and (not t_frenada_set[i])
        and v[i] <= max(v_min, 0.25 * v_max_alc[i])
    ):
        t_frenada[i] = t_actual - t_95[i]
        t_frenada_set[i] = True
    _ = max_pasos


@njit(cache=True, parallel=True)
def paso_flota_jit(
    x: np.ndarray,
    y: np.ndarray,
    rumbo: np.ndarray,
    v: np.ndarray,
    s_total: np.ndarray,
    s_max: np.ndarray,
    s_ultimo: np.ndarray,
    v_max_alc: np.ndarray,
    t_95: np.ndarray,
    t_frenada: np.ndarray,
    combustible: np.ndarray,
    desgaste: np.ndarray,
    viento_x: np.ndarray,
    viento_y: np.ndarray,
    vueltas: np.ndarray,
    pasos: np.ndarray,
    pasos_sin_avance: np.ndarray,
    idx_95: np.ndarray,
    n_choques: np.ndarray,
    t_95_set: np.ndarray,
    t_frenada_set: np.ndarray,
    chocado: np.ndarray,
    estancado: np.ndarray,
    dano: np.ndarray,
    retirado: np.ndarray,
    hist_v: np.ndarray,
    obs_out: np.ndarray,
    salida_out: np.ndarray,
    genomas: np.ndarray,
    semilla_ruido_ep: np.ndarray,
    angulos_rayos: np.ndarray,
    centro: np.ndarray,
    acumulado: np.ndarray,
    muros: np.ndarray,
    capas_arr: np.ndarray,
    offsets_arr: np.ndarray,
    activaciones_arr: np.ndarray,
    viento_base: np.ndarray,
    viento_amp: np.ndarray,
    viento_kx: np.ndarray,
    viento_ky: np.ndarray,
    viento_om: np.ndarray,
    viento_fase: np.ndarray,
    viento_dir: np.ndarray,
    pf: np.ndarray,
    pi: np.ndarray,
    st_pasos: np.ndarray,
    st_fallbacks: np.ndarray,
    trafico: np.ndarray | None = None,
) -> None:
    """Un paso ``DT`` en lockstep para toda la flota (autos activos).

    Los autos ya terminados (chocado/estancado/retirado/límite de pasos)
    se saltan,
    como en ``Carrera.paso``. Las colisiones entre autos NO se resuelven
    aquí (las hace ``Carrera`` en Python tras el paso). Los pasos de
    marcha y fallbacks del sphere tracing se acumulan en ``st_pasos`` y
    ``st_fallbacks`` (``(N,)`` int64). El tráfico opcional se pasa al
    kernel de cada auto como una matriz de tres columnas.
    """
    n = x.shape[0]
    max_pasos = pi[_PI_MAX_PASOS]
    for i in prange(n):
        if (
            chocado[i]
            or estancado[i]
            or retirado[i]
            or pasos[i] >= max_pasos
        ):
            continue
        _paso_un_auto_jit(
            i, x, y, rumbo, v, s_total, s_max, s_ultimo, v_max_alc, t_95,
            t_frenada, combustible, desgaste, viento_x, viento_y, vueltas,
            pasos, pasos_sin_avance, idx_95, n_choques, t_95_set,
            t_frenada_set, chocado, estancado, dano, retirado, hist_v,
            obs_out, salida_out,
            genomas, semilla_ruido_ep, angulos_rayos, centro, acumulado,
            muros, capas_arr, offsets_arr, activaciones_arr, viento_base,
            viento_amp, viento_kx, viento_ky, viento_om, viento_fase,
            viento_dir, pf, pi, st_pasos, st_fallbacks, trafico,
        )


@njit(cache=True, parallel=True)
def evaluar_flota_jit(
    x: np.ndarray,
    y: np.ndarray,
    rumbo: np.ndarray,
    v: np.ndarray,
    s_total: np.ndarray,
    s_max: np.ndarray,
    s_ultimo: np.ndarray,
    v_max_alc: np.ndarray,
    t_95: np.ndarray,
    t_frenada: np.ndarray,
    combustible: np.ndarray,
    desgaste: np.ndarray,
    viento_x: np.ndarray,
    viento_y: np.ndarray,
    vueltas: np.ndarray,
    pasos: np.ndarray,
    pasos_sin_avance: np.ndarray,
    idx_95: np.ndarray,
    n_choques: np.ndarray,
    t_95_set: np.ndarray,
    t_frenada_set: np.ndarray,
    chocado: np.ndarray,
    estancado: np.ndarray,
    dano: np.ndarray,
    retirado: np.ndarray,
    hist_v: np.ndarray,
    obs_out: np.ndarray,
    salida_out: np.ndarray,
    genomas: np.ndarray,
    semilla_ruido_ep: np.ndarray,
    angulos_rayos: np.ndarray,
    centro: np.ndarray,
    acumulado: np.ndarray,
    muros: np.ndarray,
    capas_arr: np.ndarray,
    offsets_arr: np.ndarray,
    activaciones_arr: np.ndarray,
    viento_base: np.ndarray,
    viento_amp: np.ndarray,
    viento_kx: np.ndarray,
    viento_ky: np.ndarray,
    viento_om: np.ndarray,
    viento_fase: np.ndarray,
    viento_dir: np.ndarray,
    pf: np.ndarray,
    pi: np.ndarray,
    st_pasos: np.ndarray,
    st_fallbacks: np.ndarray,
) -> None:
    """N episodios completos en una sola llamada (un auto por hilo lógico).

    El ``prange`` es sobre los autos y cada auto corre su propio bucle de
    pasos hasta terminar: no hay sincronización entre autos ni reducciones,
    así que el resultado no depende del número de hilos. Los pasos de
    marcha y fallbacks del sphere tracing se acumulan en ``st_pasos`` y
    ``st_fallbacks`` (``(N,)`` int64).
    """
    n = x.shape[0]
    max_pasos = pi[_PI_MAX_PASOS]
    for i in prange(n):
        for _ in range(max_pasos):
            if (
                chocado[i]
                or estancado[i]
                or retirado[i]
                or pasos[i] >= max_pasos
            ):
                break
            _paso_un_auto_jit(
                i, x, y, rumbo, v, s_total, s_max, s_ultimo, v_max_alc,
                t_95, t_frenada, combustible, desgaste, viento_x, viento_y,
                vueltas, pasos, pasos_sin_avance, idx_95, n_choques,
                t_95_set, t_frenada_set, chocado, estancado, dano,
                retirado, hist_v, obs_out, salida_out, genomas,
                semilla_ruido_ep,
                angulos_rayos, centro, acumulado, muros, capas_arr,
                offsets_arr, activaciones_arr, viento_base, viento_amp,
                viento_kx, viento_ky, viento_om, viento_fase, viento_dir,
                pf, pi, st_pasos, st_fallbacks,
            )


# ---------------------------------------------------------------------------
# Envoltorio Python: estado SoA + parámetros
# ---------------------------------------------------------------------------


def _params_flota(plantilla: "Coches") -> tuple[np.ndarray, np.ndarray, dict]:
    """Extrae ``pf``/``pi`` y los arreglos de pista/red/viento de la plantilla.

    Returns:
        Tupla ``(pf, pi, extras)`` con los parámetros y un dict con
        ``centro``, ``acumulado``, ``muros``, ``n_seg_muro``,
        ``angulos_rayos``, ``capas_arr``, ``offsets_arr``,
        ``activaciones_arr`` y los arreglos del campo de viento.
        ``pi`` indica si la observación incluye tráfico.
    """
    from .colisiones import LARGO_AUTO, ANCHO_AUTO

    pista = plantilla.pista
    pf = np.zeros(_N_PF, dtype=np.float64)
    pf[_PF_DT] = float(plantilla.DT)
    pf[_PF_G] = float(plantilla.G)
    pf[_PF_V_MAX] = float(plantilla.v_max)
    pf[_PF_V_MIN] = float(plantilla.v_min)
    pf[_PF_V_REV] = float(plantilla.v_rev)
    pf[_PF_OMEGA_MAX] = float(plantilla.omega_max)
    pf[_PF_A_LAT_MAX] = float(plantilla.a_lat_max)
    pf[_PF_TAU_ACEL] = float(plantilla.tau_acel)
    pf[_PF_TAU_FRENO] = float(plantilla.tau_freno)
    pf[_PF_FACTOR_FRENO_MAX] = float(plantilla.FACTOR_FRENO_MAX)
    pf[_PF_V_GIRO_REF] = float(plantilla.v_giro_ref)
    pf[_PF_K_ARRASTRE] = float(plantilla.k_arrastre)
    pf[_PF_FACTOR_VIENTO_LAT] = float(plantilla.factor_viento_lateral)
    pf[_PF_VIENTO_REF] = float(plantilla.viento_ref)
    pf[_PF_F_MAX] = float(plantilla.F_max)
    pf[_PF_M_BASE] = float(plantilla.m_base)
    pf[_PF_C0] = float(plantilla.c0)
    pf[_PF_C1] = float(plantilla.c1)
    pf[_PF_C2] = float(plantilla.c2)
    pf[_PF_K_RODADURA] = float(plantilla.k_rodadura)
    pf[_PF_K_DESGASTE] = float(plantilla.k_desgaste)
    pf[_PF_K_COMP] = float(plantilla.k_comp)
    pf[_PF_MU_COMPUESTO] = float(plantilla.mu_compuesto)
    pf[_PF_FACTOR_MU_CLIMA] = float(plantilla._factor_mu_clima)
    pf[_PF_PRECIP] = float(plantilla.precipitacion_mm_h)
    pf[_PF_NIEVE] = float(plantilla.nieve_mm_h)
    pf[_PF_R_EF] = float(
        r_max_efectivo(
            plantilla.r_max, pista.semiancho, plantilla.nieve_mm_h
        )
    )
    pf[_PF_SEMIANCHO] = float(pista.semiancho)
    pf[_PF_SDF_MARGEN] = float(pista.sdf_margen)
    pf[_PF_K_DANO] = float(plantilla.k_dano)
    pf[_PF_K_FUGA] = float(plantilla.k_fuga)
    pf[_PF_D_UMBRAL_RETIRO] = float(plantilla.d_umbral_retiro)
    pf[_PF_D_DEGRADA_FRENO] = float(plantilla.d_degrada_freno)
    pf[_PF_D_DEGRADA_GIRO] = float(plantilla.d_degrada_giro)
    pf[_PF_D_DEGRADA_VMAX] = float(plantilla.d_degrada_vmax)
    pf[_PF_LONGITUD] = float(pista.longitud_total)
    pf[_PF_STALL_AVANCE_MIN] = float(plantilla.stall_avance_min)
    pf[_PF_HL] = 0.5 * float(LARGO_AUTO)
    pf[_PF_HW] = 0.5 * float(ANCHO_AUTO)

    viento = plantilla.viento
    if viento is not None:
        viento_base = np.ascontiguousarray(viento.base, dtype=np.float64)
        viento_amp = np.ascontiguousarray(viento.amplitudes, dtype=np.float64)
        viento_kx = np.ascontiguousarray(viento.kx, dtype=np.float64)
        viento_ky = np.ascontiguousarray(viento.ky, dtype=np.float64)
        viento_om = np.ascontiguousarray(viento.omegas, dtype=np.float64)
        viento_fase = np.ascontiguousarray(viento.fases, dtype=np.float64)
        viento_dir = np.ascontiguousarray(
            viento.direcciones, dtype=np.float64
        )
        tiene_tunel = 0
        tunel_ini = 0.0
        tunel_fin = 0.0
        if viento.tunel_s is not None:
            tiene_tunel = 1
            tunel_ini, tunel_fin = (
                float(viento.tunel_s[0]),
                float(viento.tunel_s[1]),
            )
        pf[_PF_TUNEL_INI] = tunel_ini
        pf[_PF_TUNEL_FIN] = tunel_fin
        pf[_PF_FACTOR_TUNEL] = float(viento.factor_tunel)
    else:
        viento_base = np.zeros(2, dtype=np.float64)
        vacio = np.empty(0, dtype=np.float64)
        viento_amp = viento_kx = viento_ky = viento_om = viento_fase = (
            viento_dir
        ) = vacio
        tiene_tunel = 0
        pf[_PF_FACTOR_TUNEL] = 1.0

    pi = np.zeros(_N_PI, dtype=np.int64)
    pi[_PI_STALL_PASOS] = int(plantilla.stall_pasos)
    pi[_PI_MAX_PASOS] = int(plantilla.max_pasos)
    pi[_PI_VENTANA] = int(
        min(plantilla.VENTANA_MUROS, plantilla._n_segmentos_muro - 1)
    )
    pi[_PI_N_ENTRADAS] = int(plantilla.n_entradas)
    pi[_PI_N_SEG_MURO] = int(plantilla._n_segmentos_muro)
    pi[_PI_TIENE_VIENTO] = 1 if viento is not None else 0
    pi[_PI_TIENE_TUNEL] = tiene_tunel
    pi[_PI_REVERSA] = 1 if plantilla.reversa else 0
    pi[_PI_VIENTO_EN_OBS] = 1 if plantilla.viento_en_obs else 0
    pi[_PI_COMBUSTIBLE_EN_OBS] = 1 if plantilla.combustible_en_obs else 0
    pi[_PI_TRAFICO_EN_OBS] = int(plantilla.trafico_en_obs)
    pi[_PI_PITS_ACTIVO] = 1 if plantilla.pits_activo else 0

    extras = {
        "centro": np.ascontiguousarray(pista.centro, dtype=np.float64),
        "acumulado": np.ascontiguousarray(pista.acumulado, dtype=np.float64),
        "muros": np.ascontiguousarray(
            plantilla.segmentos_muro, dtype=np.float64
        ),
        "angulos_rayos": np.ascontiguousarray(
            plantilla.angulos_rayos_rad, dtype=np.float64
        ),
        "capas_arr": np.ascontiguousarray(
            plantilla.red._capas_arr, dtype=np.int64
        ),
        "offsets_arr": np.ascontiguousarray(
            plantilla.red._offsets_arr, dtype=np.int64
        ),
        "activaciones_arr": np.ascontiguousarray(
            plantilla.red._activaciones_arr, dtype=np.int64
        ),
        "viento_base": viento_base,
        "viento_amp": viento_amp,
        "viento_kx": viento_kx,
        "viento_ky": viento_ky,
        "viento_om": viento_om,
        "viento_fase": viento_fase,
        "viento_dir": viento_dir,
    }
    return pf, pi, extras


def _mezclar_semilla_ruido(
    semillas_episodio: np.ndarray, semillas_ruido: np.ndarray
) -> np.ndarray:
    """Mezcla de semillas igual que ``Coches._semilla_ruido_episodio``.

    ``(semilla_episodio * 1000003 + semilla_ruido) % 2**63``, calculada
    con enteros de Python (exacta) y devuelta como ``int64``.
    """
    return np.array(
        [
            (int(se) * 1000003 + int(sr)) % (2**63)
            for se, sr in zip(semillas_episodio, semillas_ruido)
        ],
        dtype=np.int64,
    )


def _semillas_int64(valores) -> np.ndarray:
    """Semillas como ``int64`` aplicando ``% 2**63`` ANTES de convertir.

    Una semilla >= 2**63 es válida en ``Coches.reset``/``default_rng``,
    pero ``np.asarray(..., dtype=np.int64)`` lanzaría ``OverflowError``
    antes de aplicar el módulo de la mezcla. El módulo conmuta con la
    mezcla de :func:`_mezclar_semilla_ruido`, así que el ruido no cambia.
    """
    return np.array(
        [int(v) % (2**63) for v in np.asarray(valores, dtype=object).reshape(-1)],
        dtype=np.int64,
    )


def _hist_v_vacio(n: int, max_pasos: int) -> np.ndarray:
    """Historial ``(N, max_pasos)`` con guarda explícita de memoria."""
    if int(n) * int(max_pasos) > _MAX_HIST_ELEMENTOS:
        raise ValueError(
            "hist_v (%d x %d) supera el límite de %d elementos (~512 MB); "
            "reduce N o max_pasos." % (n, max_pasos, _MAX_HIST_ELEMENTOS)
        )
    return np.zeros((int(n), int(max_pasos)), dtype=np.float64)


class Flota:
    """Flota de N autos ``Coches`` en estado SoA, lista para los kernels.

    Se construye desde un ``Coches`` plantilla (aporta pista, física,
    viento, clima y red) y una población de genomas. El estado inicial es
    el de ``reset`` + ``colocar_en(s, lateral)`` por auto, o el estado
    completo de una lista de ``Coches`` (vía :meth:`desde_coches`).
    """

    def __init__(
        self,
        plantilla: "Coches",
        genomas,
        semillas_episodio=None,
        semillas_ruido=None,
        s_inicial=None,
        lateral_inicial=None,
        _estados: dict | None = None,
    ) -> None:
        """Crea la flota.

        Inicializa además en ceros los acumuladores ``st_pasos`` y
        ``st_fallbacks`` (``(N,)`` int64) del sphere tracing, que los
        kernels van sumando en cada paso (ver :meth:`stats_sphere_tracing`).

        Args:
            plantilla: ``Coches`` que aporta todos los parámetros.
            genomas: Población ``(N, n_parametros)``; los genomas legacy
                se expanden con ``plantilla.adaptar_genoma`` según la red de la plantilla.
            semillas_episodio: Semilla de episodio por auto (``int``);
                por defecto 0 para todos.
            semillas_ruido: Base de ruido por auto; por defecto
                ``arange(N)`` (como la parrilla de ``Carrera``).
            s_inicial: Longitud de arco inicial por auto (0 por defecto).
            lateral_inicial: Desplazamiento lateral inicial por auto.
            _estados: Uso interno de :meth:`desde_coches`: dict con el
                estado completo ya extraído de objetos ``Coches``.
        """
        self.plantilla = plantilla
        genomas_arr = np.asarray(genomas, dtype=np.float64)
        if genomas_arr.ndim != 2:
            raise ValueError(
                "genomas debe ser 2D (N, n_parametros), recibido %s."
                % (genomas_arr.shape,)
            )
        n = int(genomas_arr.shape[0])
        if n == 0:
            raise ValueError("La flota necesita al menos un auto.")
        self.n = n
        self.n_parametros = int(plantilla.red.n_parametros)
        adaptados = np.empty((n, self.n_parametros), dtype=np.float64)
        for k in range(n):
            adaptados[k] = plantilla.adaptar_genoma(genomas_arr[k])
        self.genomas = np.ascontiguousarray(adaptados, dtype=np.float64)

        if semillas_episodio is None:
            semillas_episodio = np.zeros(n, dtype=np.int64)
        if semillas_ruido is None:
            semillas_ruido = np.arange(n, dtype=np.int64)
        # Normalizar ANTES de mezclar (ver _semillas_int64).
        self.semillas_episodio = _semillas_int64(semillas_episodio)
        self.semillas_ruido = _semillas_int64(semillas_ruido)
        self.semilla_ruido_ep = _mezclar_semilla_ruido(
            self.semillas_episodio, self.semillas_ruido
        )

        self.pf, self.pi, self.extras = _params_flota(plantilla)
        self.max_pasos = int(self.pi[_PI_MAX_PASOS])
        self.longitud = float(plantilla.pista.longitud_total)
        self.bonus_vuelta = float(plantilla.bonus_vuelta)
        self._coef_a = float(plantilla.coef_a)
        self._penalizacion_choque = float(plantilla.coef_d)
        self.n_entradas = int(plantilla.n_entradas)
        self._factor_mu_clima = float(plantilla._factor_mu_clima)
        self._precip = float(plantilla.precipitacion_mm_h)
        self._nieve = float(plantilla.nieve_mm_h)
        self._m_base = float(plantilla.m_base)
        self._mu_compuesto = float(plantilla.mu_compuesto)
        self._compuesto = plantilla.compuesto

        # Estado SoA.
        self.x = np.zeros(n, dtype=np.float64)
        self.y = np.zeros(n, dtype=np.float64)
        self.rumbo = np.zeros(n, dtype=np.float64)
        self.v = np.zeros(n, dtype=np.float64)
        self.s_total = np.zeros(n, dtype=np.float64)
        self.s_max = np.zeros(n, dtype=np.float64)
        self.s_ultimo = np.zeros(n, dtype=np.float64)
        self.v_max_alc = np.zeros(n, dtype=np.float64)
        self.t_95 = np.zeros(n, dtype=np.float64)
        self.t_frenada = np.zeros(n, dtype=np.float64)
        self.combustible = np.zeros(n, dtype=np.float64)
        self.desgaste = np.zeros(n, dtype=np.float64)
        self.viento_x = np.zeros(n, dtype=np.float64)
        self.viento_y = np.zeros(n, dtype=np.float64)
        self.vueltas = np.zeros(n, dtype=np.int64)
        self.pasos = np.zeros(n, dtype=np.int64)
        self.pasos_sin_avance = np.zeros(n, dtype=np.int64)
        self.idx_95 = np.zeros(n, dtype=np.int64)
        self.n_choques = np.zeros(n, dtype=np.int64)
        self.t_95_set = np.zeros(n, dtype=np.bool_)
        self.t_frenada_set = np.zeros(n, dtype=np.bool_)
        self.chocado = np.zeros(n, dtype=np.bool_)
        self.estancado = np.zeros(n, dtype=np.bool_)
        self.dano = np.zeros(n, dtype=np.float64)
        self.retirado = np.zeros(n, dtype=np.bool_)
        self.hist_v = _hist_v_vacio(n, self.max_pasos)
        self.obs_out = np.zeros((n, 13), dtype=np.float64)
        self.salida_out = np.zeros((n, plantilla.n_salidas), dtype=np.float64)
        # Contadores del sphere tracing (se acumulan en los kernels):
        # pasos de marcha y fallbacks a intersección directa por auto.
        self.st_pasos = np.zeros(n, dtype=np.int64)
        self.st_fallbacks = np.zeros(n, dtype=np.int64)

        if _estados is not None:
            self._cargar_estados(_estados)
        else:
            if s_inicial is None:
                s_inicial = np.zeros(n, dtype=np.float64)
            if lateral_inicial is None:
                lateral_inicial = np.zeros(n, dtype=np.float64)
            s_inicial = np.asarray(s_inicial, dtype=np.float64).reshape(n)
            lateral_inicial = np.asarray(
                lateral_inicial, dtype=np.float64
            ).reshape(n)
            pista = plantilla.pista
            for k in range(n):
                # Igual que Coches.colocar_en(s, lateral) tras reset().
                px, py, tang = pista.punto_en(float(s_inicial[k]))
                nxx, nyy = -math.sin(tang), math.cos(tang)
                self.x[k] = px + float(lateral_inicial[k]) * nxx
                self.y[k] = py + float(lateral_inicial[k]) * nyy
                self.rumbo[k] = tang
                self.s_ultimo[k] = float(s_inicial[k]) % self.longitud
            self.v[:] = float(plantilla.v_min)
            self.v_max_alc[:] = float(plantilla.v_min)
            self.combustible[:] = float(plantilla.F_max)
            self.desgaste[:] = 1.0

    # -- construcción desde objetos Coches --------------------------------

    @classmethod
    def desde_coches(
        cls,
        coches,
        genomas,
        observaciones=None,
        salidas=None,
    ) -> "Flota":
        """Crea la flota copiando el estado completo de ``coches``.

        Args:
            coches: Lista de ``Coches`` (misma pista y configuración).
            genomas: Población ``(N, n_parametros)`` en el mismo orden.
            observaciones: Últimas observaciones por auto (para
                inicializar ``obs_out``); si se omiten quedan a cero.
            salidas: Últimas salidas de red por auto (igual).
        """
        if len(coches) == 0:
            raise ValueError("desde_coches necesita al menos un coche.")
        plantilla = coches[0]
        estados: dict[str, Any] = {
            "x": np.array([c.x for c in coches], dtype=np.float64),
            "y": np.array([c.y for c in coches], dtype=np.float64),
            "rumbo": np.array([c.rumbo for c in coches], dtype=np.float64),
            "v": np.array([c.v for c in coches], dtype=np.float64),
            "s_total": np.array([c.s_total for c in coches], dtype=np.float64),
            "s_max": np.array([c.s_max for c in coches], dtype=np.float64),
            "s_ultimo": np.array(
                [c._s_ultimo for c in coches], dtype=np.float64
            ),
            "v_max_alc": np.array(
                [c.v_max_alcanzada for c in coches], dtype=np.float64
            ),
            "t_95": np.array(
                [c._t_95 if c._t_95 is not None else 0.0 for c in coches],
                dtype=np.float64,
            ),
            "t_95_set": np.array(
                [c._t_95 is not None for c in coches], dtype=np.bool_
            ),
            "t_frenada": np.array(
                [
                    c.t_frenada if c.t_frenada is not None else 0.0
                    for c in coches
                ],
                dtype=np.float64,
            ),
            "t_frenada_set": np.array(
                [c.t_frenada is not None for c in coches], dtype=np.bool_
            ),
            "combustible": np.array(
                [c.combustible for c in coches], dtype=np.float64
            ),
            "desgaste": np.array(
                [c.desgaste for c in coches], dtype=np.float64
            ),
            "viento_x": np.array(
                [c._viento_actual[0] for c in coches], dtype=np.float64
            ),
            "viento_y": np.array(
                [c._viento_actual[1] for c in coches], dtype=np.float64
            ),
            "vueltas": np.array([c.vueltas for c in coches], dtype=np.int64),
            "pasos": np.array([c.pasos for c in coches], dtype=np.int64),
            "pasos_sin_avance": np.array(
                [c._pasos_sin_avance for c in coches], dtype=np.int64
            ),
            "idx_95": np.array([c._idx_95 for c in coches], dtype=np.int64),
            "n_choques": np.array(
                [c.n_choques for c in coches], dtype=np.int64
            ),
            "chocado": np.array([c.chocado for c in coches], dtype=np.bool_),
            "estancado": np.array(
                [c.estancado for c in coches], dtype=np.bool_
            ),
            "dano": np.array([c.dano for c in coches], dtype=np.float64),
            "retirado": np.array(
                [c.retirado for c in coches], dtype=np.bool_
            ),
            "semillas_episodio": _semillas_int64(
                [c._semilla_episodio for c in coches]
            ),
            "semillas_ruido": _semillas_int64(
                [c.semilla_ruido for c in coches]
            ),
            "hist_v": _hist_v_vacio(len(coches), int(plantilla.max_pasos)),
        }
        for k, c in enumerate(coches):
            hist = list(c._hist_v)
            if hist:
                estados["hist_v"][k, : len(hist)] = np.asarray(
                    hist, dtype=np.float64
                )
        flota = cls(
            plantilla,
            genomas,
            semillas_episodio=estados["semillas_episodio"],
            semillas_ruido=estados["semillas_ruido"],
            _estados=estados,
        )
        if observaciones is not None:
            arr_obs = np.asarray(observaciones, dtype=np.float64)
            flota.obs_out[:, : arr_obs.shape[1]] = arr_obs
        if salidas is not None:
            flota.salida_out[:, :] = np.asarray(salidas, dtype=np.float64)
        return flota

    def _cargar_estados(self, estados: dict[str, Any]) -> None:
        """Copia un dict de estado (como el de :meth:`desde_coches`)."""
        for clave in (
            "x", "y", "rumbo", "v", "s_total", "s_max", "s_ultimo",
            "v_max_alc", "t_95", "t_frenada", "combustible", "desgaste",
            "viento_x", "viento_y", "vueltas", "pasos", "pasos_sin_avance",
            "idx_95", "n_choques", "t_95_set", "t_frenada_set", "chocado",
            "estancado", "dano", "retirado", "hist_v",
        ):
            getattr(self, clave)[:] = estados[clave]

    # -- sincronización con objetos Coches ----------------------------------

    def sincronizar_desde_coches(self, coches, solo_choques: bool = False) -> None:
        """Recarga el estado SoA desde los objetos ``Coches`` dados.

        Args:
            coches: Lista de ``Coches`` en el mismo orden de la flota.
            solo_choques: Si es ``True`` solo se copian ``v``,
                ``n_choques``, ``dano``, ``combustible`` y ``retirado``:
                es el caso del bucle de ``Carrera``, donde la flota ya
                es dueña de todo el estado y lo único que Python muta
                entre pasos es ``registrar_choque_entre_autos`` (mitad
                de velocidad + contador + daño + fuga de combustible).
                Evita reconstruir el historial ``(N, max_pasos)`` en
                cada paso.
        """
        if solo_choques:
            self.v[:] = np.array([c.v for c in coches], dtype=np.float64)
            self.n_choques[:] = np.array(
                [c.n_choques for c in coches], dtype=np.int64
            )
            self.dano[:] = np.array(
                [c.dano for c in coches], dtype=np.float64
            )
            self.combustible[:] = np.array(
                [c.combustible for c in coches], dtype=np.float64
            )
            self.retirado[:] = np.array(
                [c.retirado for c in coches], dtype=np.bool_
            )
            return
        estados = {
            "x": np.array([c.x for c in coches], dtype=np.float64),
            "y": np.array([c.y for c in coches], dtype=np.float64),
            "rumbo": np.array([c.rumbo for c in coches], dtype=np.float64),
            "v": np.array([c.v for c in coches], dtype=np.float64),
            "s_total": np.array([c.s_total for c in coches], dtype=np.float64),
            "s_max": np.array([c.s_max for c in coches], dtype=np.float64),
            "s_ultimo": np.array(
                [c._s_ultimo for c in coches], dtype=np.float64
            ),
            "v_max_alc": np.array(
                [c.v_max_alcanzada for c in coches], dtype=np.float64
            ),
            "t_95": np.array(
                [c._t_95 if c._t_95 is not None else 0.0 for c in coches],
                dtype=np.float64,
            ),
            "t_95_set": np.array(
                [c._t_95 is not None for c in coches], dtype=np.bool_
            ),
            "t_frenada": np.array(
                [
                    c.t_frenada if c.t_frenada is not None else 0.0
                    for c in coches
                ],
                dtype=np.float64,
            ),
            "t_frenada_set": np.array(
                [c.t_frenada is not None for c in coches], dtype=np.bool_
            ),
            "combustible": np.array(
                [c.combustible for c in coches], dtype=np.float64
            ),
            "desgaste": np.array(
                [c.desgaste for c in coches], dtype=np.float64
            ),
            "viento_x": np.array(
                [c._viento_actual[0] for c in coches], dtype=np.float64
            ),
            "viento_y": np.array(
                [c._viento_actual[1] for c in coches], dtype=np.float64
            ),
            "vueltas": np.array([c.vueltas for c in coches], dtype=np.int64),
            "pasos": np.array([c.pasos for c in coches], dtype=np.int64),
            "pasos_sin_avance": np.array(
                [c._pasos_sin_avance for c in coches], dtype=np.int64
            ),
            "idx_95": np.array([c._idx_95 for c in coches], dtype=np.int64),
            "n_choques": np.array(
                [c.n_choques for c in coches], dtype=np.int64
            ),
            "chocado": np.array([c.chocado for c in coches], dtype=np.bool_),
            "estancado": np.array(
                [c.estancado for c in coches], dtype=np.bool_
            ),
            "dano": np.array([c.dano for c in coches], dtype=np.float64),
            "retirado": np.array(
                [c.retirado for c in coches], dtype=np.bool_
            ),
            "hist_v": _hist_v_vacio(len(coches), self.max_pasos),
        }
        for k, c in enumerate(coches):
            hist = list(c._hist_v)
            if hist:
                estados["hist_v"][k, : len(hist)] = np.asarray(
                    hist, dtype=np.float64
                )
        self._cargar_estados(estados)
        self.semillas_episodio = _semillas_int64(
            [c._semilla_episodio for c in coches]
        )
        self.semillas_ruido = _semillas_int64(
            [c.semilla_ruido for c in coches]
        )
        self.semilla_ruido_ep = _mezclar_semilla_ruido(
            self.semillas_episodio, self.semillas_ruido
        )

    def sincronizar_a_coches(self, coches) -> None:
        """Escribe el estado SoA de vuelta en los objetos ``Coches``."""
        for k, c in enumerate(coches):
            c.x = float(self.x[k])
            c.y = float(self.y[k])
            c.posicion = (float(self.x[k]), float(self.y[k]))
            c.rumbo = float(self.rumbo[k])
            c.v = float(self.v[k])
            c.s_total = float(self.s_total[k])
            c.s_max = float(self.s_max[k])
            c._s_ultimo = float(self.s_ultimo[k])
            c.v_max_alcanzada = float(self.v_max_alc[k])
            c._t_95 = (
                float(self.t_95[k]) if bool(self.t_95_set[k]) else None
            )
            c.t_v_max = (
                c._t_95 if c.v_max_alcanzada >= 1.0 else None
            )
            c.t_frenada = (
                float(self.t_frenada[k])
                if bool(self.t_frenada_set[k])
                else None
            )
            c.combustible = float(self.combustible[k])
            c.desgaste = float(self.desgaste[k])
            c._viento_actual = np.array(
                [float(self.viento_x[k]), float(self.viento_y[k])],
                dtype=np.float64,
            )
            c.vueltas = int(self.vueltas[k])
            c.pasos = int(self.pasos[k])
            c._pasos_sin_avance = int(self.pasos_sin_avance[k])
            c._idx_95 = int(self.idx_95[k])
            c.n_choques = int(self.n_choques[k])
            c.chocado = bool(self.chocado[k])
            c.estancado = bool(self.estancado[k])
            c.dano = float(self.dano[k])
            c.retirado = bool(self.retirado[k])
            c._hist_v = self.hist_v[k, : int(self.pasos[k])].tolist()

    # -- ejecución ----------------------------------------------------------

    def _args_kernel(self) -> tuple:
        """Tupla de argumentos de los kernels, en orden fijo.

        Los dos últimos elementos son ``st_pasos`` y ``st_fallbacks``
        (``(N,)`` int64) con los pasos de marcha y los fallbacks del
        sphere tracing acumulados por auto.
        """
        e = self.extras
        return (
            self.x, self.y, self.rumbo, self.v, self.s_total, self.s_max,
            self.s_ultimo, self.v_max_alc, self.t_95, self.t_frenada,
            self.combustible, self.desgaste, self.viento_x, self.viento_y,
            self.vueltas, self.pasos, self.pasos_sin_avance, self.idx_95,
            self.n_choques, self.t_95_set, self.t_frenada_set, self.chocado,
            self.estancado, self.dano, self.retirado, self.hist_v,
            self.obs_out, self.salida_out,
            self.genomas, self.semilla_ruido_ep, e["angulos_rayos"],
            e["centro"], e["acumulado"], e["muros"], e["capas_arr"],
            e["offsets_arr"], e["activaciones_arr"], e["viento_base"],
            e["viento_amp"], e["viento_kx"], e["viento_ky"], e["viento_om"],
            e["viento_fase"], e["viento_dir"], self.pf, self.pi,
            self.st_pasos, self.st_fallbacks,
        )

    def paso(self, trafico: np.ndarray | None = None) -> None:
        """Avanza toda la flota un paso, con tráfico neutro por defecto.

        Si Carrera pasa tráfico, la matriz tiene una fila por auto con
        dos distancias normalizadas y el indicador de congelar el stall.
        """
        if trafico is not None and trafico.shape != (self.n, 3):
            raise ValueError("El tráfico debe tener forma (n_autos, 3).")
        paso_flota_jit(*self._args_kernel(), trafico)

    def evaluar(self, max_pasos: int | None = None) -> tuple[
        np.ndarray, list[dict[str, Any]], np.ndarray
    ]:
        """Corre los N episodios hasta terminar y devuelve resultados.

        Args:
            max_pasos: Límite de pasos por episodio; por defecto el de la
                plantilla. Debe ser ``<=`` el máximo de la plantilla (el
                historial ``hist_v`` se dimensionó con él).

        Nota: la flota conserva su estado entre llamadas; una segunda
        llamada sobre la misma instancia retoma desde el estado final
        de la anterior (los episodios ya terminados salen en la primera
        iteración). Para una evaluación nueva, crea otra ``Flota``
        (como hace :func:`evaluar_poblacion_lote`).

        Returns:
            Tupla ``(aptitudes, telemetrias, pasos)`` con la aptitud por
            auto (``float64 (N,)``), la telemetría por auto (misma forma
            que ``Coches.telemetria()``) y los pasos ejecutados ``(N,)``.
        """
        if max_pasos is not None:
            max_pasos = int(max_pasos)
            if max_pasos > self.max_pasos:
                raise ValueError(
                    "max_pasos (%d) mayor que el de la plantilla (%d)."
                    % (max_pasos, self.max_pasos)
                )
            anterior = int(self.pi[_PI_MAX_PASOS])
            self.pi[_PI_MAX_PASOS] = max_pasos
            try:
                evaluar_flota_jit(*self._args_kernel())
            finally:
                self.pi[_PI_MAX_PASOS] = anterior
        else:
            evaluar_flota_jit(*self._args_kernel())
        return self.aptitudes(), self.telemetrias(), self.pasos.copy()

    def aptitudes(self) -> np.ndarray:
        """Devuelve la aptitud individual por progreso, vueltas y choques."""
        return (
            self._coef_a * self.s_total
            + self.bonus_vuelta * self.vueltas
            - self._penalizacion_choque * self.n_choques
        ).astype(np.float64)

    def stats_sphere_tracing(self) -> dict[str, int | float]:
        """Estadísticas acumuladas del sphere tracing en la flota.

        ``pasos`` es el total de pasos de marcha, ``fallbacks`` los rayos
        que cayeron a la intersección directa, ``rayos`` el total de rayos
        lanzados (7 por paso y auto) y ``pasos_por_rayo`` la media de pasos
        de marcha por rayo.
        """
        rayos = 7 * int(self.pasos.sum())
        pasos_st = int(self.st_pasos.sum())
        return {
            "pasos": pasos_st,
            "fallbacks": int(self.st_fallbacks.sum()),
            "rayos": rayos,
            "pasos_por_rayo": (pasos_st / rayos) if rayos > 0 else 0.0,
        }

    def telemetrias(self) -> list[dict[str, Any]]:
        """Telemetría por auto, con las mismas claves que ``Coches``."""
        out: list[dict[str, Any]] = []
        for k in range(self.n):
            v_max = float(self.v_max_alc[k])
            t_acel = (
                float(self.t_95[k])
                if bool(self.t_95_set[k]) and v_max >= 1.0
                else None
            )
            mu_ef = (
                self._mu_compuesto
                * (0.5 + 0.5 * float(self.desgaste[k]))
                * self._factor_mu_clima
            )
            out.append(
                {
                    "aptitud": float(
                        self._coef_a * self.s_total[k]
                        + self.bonus_vuelta * int(self.vueltas[k])
                        - self._penalizacion_choque * int(self.n_choques[k])
                    ),
                    "v_max": v_max,
                    "t_aceleracion": t_acel,
                    "t_frenada": (
                        float(self.t_frenada[k])
                        if bool(self.t_frenada_set[k])
                        else None
                    ),
                    "progreso": float(self.s_total[k] / self.longitud),
                    "pasos": int(self.pasos[k]),
                    "vueltas": int(self.vueltas[k]),
                    "chocado": bool(self.chocado[k]),
                    "n_choques": int(self.n_choques[k]),
                    "en_pits": False,
                    "en_parada": False,
                    "compuesto": self._compuesto,
                    "paradas_pits": 0,
                    "tiempo_paradas": 0.0,
                    "dano": float(self.dano[k]),
                    "retirado": bool(self.retirado[k]),
                    "estancado": bool(self.estancado[k]),
                    "viento_ms": float(
                        math.hypot(
                            float(self.viento_x[k]),
                            float(self.viento_y[k]),
                        )
                    ),
                    "combustible": float(self.combustible[k]),
                    "masa": float(self._m_base + float(self.combustible[k])),
                    "desgaste": float(self.desgaste[k]),
                    "mu_efectivo": float(mu_ef),
                    "factor_mu_clima": float(self._factor_mu_clima),
                    "precipitacion_mm_h": float(self._precip),
                    "nieve_mm_h": float(self._nieve),
                }
            )
        return out


def evaluar_poblacion_lote(
    plantilla: "Coches",
    poblacion,
    semillas_episodio,
    max_pasos: int | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Evalúa una población completa en una sola llamada al kernel.

    Equivale a ``N`` llamadas a ``plantilla.ejecutar_episodio`` con las
    semillas dadas (la plantilla aporta clima/viento/red; su
    ``semilla_ruido`` se usa para todos los autos, como en el camino
    escalar de ``entrenar``).

    Args:
        plantilla: ``Coches`` que aporta parámetros (su estado no cambia).
        poblacion: Población ``(N, n_parametros)`` (se admiten 68/80/86/98).
        semillas_episodio: Semilla de episodio por individuo.
        max_pasos: Límite de pasos por episodio (por defecto el de la
            plantilla).

    Returns:
        Tupla ``(aptitudes (N,), telemetrias)`` en el orden de la población.
    """
    poblacion_arr = np.asarray(poblacion, dtype=np.float64)
    n = int(poblacion_arr.shape[0])
    flota = Flota(
        plantilla,
        poblacion_arr,
        semillas_episodio=semillas_episodio,
        semillas_ruido=np.full(n, int(plantilla.semilla_ruido), dtype=np.int64),
    )
    aptitudes, telemetrias, _ = flota.evaluar(max_pasos=max_pasos)
    return aptitudes, telemetrias
