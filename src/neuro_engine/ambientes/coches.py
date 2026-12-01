"""Ambiente de coches 2D para neuroevolución con sensores de rayos."""

import math
from typing import Any
import numpy as np

from ..ambiente import Ambiente, sigmoid_estable
from ..pista import Pista, R_MAX_FACTOR, pista_por_defecto
from ..colisiones import (
    ANCHO_AUTO as _ANCHO_AUTO,
    LARGO_AUTO as _LARGO_AUTO,
    esquinas_obb,
    obb_choca_muros,
)
from ..rayos import rayos_sphere_tracing
from ..hiperparametros import (
    ANCHOS_OCULTOS, ENGINE_DEFECTO, PITS_DEFECTO, HiperparametrosPits, validar_tope,
)
from ..red import Red, offsets_capas
from ..viento import CampoViento
from ..clima import (
    factor_mu_clima,
    r_max_efectivo,
    ruido_rayo,
    vector_viento_base,
)
from ..clima_pistas import muestra_clima


N_PARAMETROS_V1: int = 68  # red 8 -> 6 -> 2 (observacion v1, sin viento)
N_PARAMETROS_V2: int = 80  # red 10 -> 6 -> 2 (observacion v2, con viento)
N_PARAMETROS_V3: int = 86  # red 11 -> 6 -> 2 (observacion v3, con viento y combustible)


N_PARAMETROS_V4: int = 98
ALCANCE_TRAFICO: float = 60.0


def expandir_genoma_a_v4(genoma) -> np.ndarray:
    """Convierte un genoma v1, v2 o v3 a v4 y devuelve sus 98 parámetros.

    Las dos filas de tráfico se inicializan a cero. El resto conserva su
    posición relativa en la red, incluidos los sesgos.
    """
    anterior = np.asarray(genoma, dtype=np.float64)
    if anterior.shape != (N_PARAMETROS_V3,):
        anterior = expandir_genoma_a_v3(anterior)
    nuevo = np.zeros(N_PARAMETROS_V4, dtype=np.float64)
    nuevo[:66] = anterior[:66]
    nuevo[78:] = anterior[66:]
    return nuevo


def expandir_poblacion_a_v4(poblacion) -> np.ndarray:
    """Devuelve una matriz v4 con cada fila de la población de entrada adaptada."""
    poblacion = np.asarray(poblacion, dtype=np.float64)
    if poblacion.ndim != 2 or poblacion.shape[1] not in (
        N_PARAMETROS_V1, N_PARAMETROS_V2, N_PARAMETROS_V3, N_PARAMETROS_V4
    ):
        raise ValueError(f"Forma de población incompatible con v4: {poblacion.shape}.")
    if poblacion.shape[1] == N_PARAMETROS_V4:
        return poblacion
    resultado = np.empty((len(poblacion), N_PARAMETROS_V4), dtype=np.float64)
    for indice, genoma in enumerate(poblacion):
        resultado[indice] = expandir_genoma_a_v4(genoma)
    return resultado


def expandir_genoma_legacy(genoma):
    """Expande un genoma v1 (68) a v2 (80) para seguir usandolo con viento.

    Las filas de pesos de las 8 entradas originales se copian tal cual y
    las 2 filas nuevas (viento longitudinal y lateral) se inicializan a
    cero: el genoma expandido se comporta exactamente como el original
    con viento desactivado (W = 0) y la evolucion puede aprender despues
    a usar las entradas de viento. Sesgos y segunda capa se copian
    intactos.
    """
    g = np.asarray(genoma, dtype=np.float64)
    if g.ndim != 1 or g.shape[0] != N_PARAMETROS_V1:
        raise ValueError(
            "Genoma legacy debe ser 1D de longitud %d, recibido forma %s."
            % (N_PARAMETROS_V1, g.shape)
        )
    off_v1, _ = offsets_capas([8, 6, 2])
    off_v2, _ = offsets_capas([10, 6, 2])
    nuevo = np.zeros(N_PARAMETROS_V2, dtype=np.float64)
    # Capa 1: W legacy (8, 6) -> filas 0..7 de W v2 (10, 6); sesgos igual.
    w_v1 = g[int(off_v1[0]):int(off_v1[0]) + 8 * 6].reshape(8, 6)
    nuevo[int(off_v2[0]):int(off_v2[0]) + 8 * 6] = w_v1.reshape(-1)
    nuevo[int(off_v2[0]) + 10 * 6:int(off_v2[0]) + 10 * 6 + 6] = g[
        int(off_v1[0]) + 8 * 6:int(off_v1[0]) + 8 * 6 + 6
    ]
    # Capa 2: identica en v1 y v2 (6 -> 2).
    nuevo[int(off_v2[1]):] = g[int(off_v1[1]):]
    return nuevo


def expandir_poblacion_legacy(poblacion):
    """Expande cada genoma de una poblacion v1 (N, 68) a v2 (N, 80)."""
    pob = np.asarray(poblacion, dtype=np.float64)
    if pob.ndim != 2 or pob.shape[1] != N_PARAMETROS_V1:
        raise ValueError(
            "Poblacion legacy debe ser 2D con 68 columnas, recibido %s." % (pob.shape,)
        )
    return np.array([expandir_genoma_legacy(g) for g in pob], dtype=np.float64)


def expandir_genoma_a_v3(genoma) -> np.ndarray:
    """Expande un genoma v1 (68) o v2 (80) a v3 (86) con ceros en filas nuevas.

    De v1 (68) a v3 (86) rellena con cero las filas de viento (8 y 9) y la de
    combustible (10). De v2 (80) a v3 (86) rellena con cero solo la fila de
    combustible (10). Sesgos y segunda capa se copian intactos.
    """
    g = np.asarray(genoma, dtype=np.float64)
    if g.ndim != 1 or g.shape[0] not in (N_PARAMETROS_V1, N_PARAMETROS_V2):
        raise ValueError(
            "Genoma para expandir a v3 debe ser 1D de longitud 68 u 80, recibido forma %s."
            % (g.shape,)
        )
    n_in = 8 if g.shape[0] == N_PARAMETROS_V1 else 10
    off_orig, _ = offsets_capas([n_in, 6, 2])
    off_v3, _ = offsets_capas([11, 6, 2])
    nuevo = np.zeros(N_PARAMETROS_V3, dtype=np.float64)
    # Capa 1: W original (n_in, 6) -> primeras n_in filas de W v3 (11, 6); sesgos igual.
    nuevo[int(off_v3[0]):int(off_v3[0]) + n_in * 6] = g[
        int(off_orig[0]):int(off_orig[0]) + n_in * 6
    ]
    nuevo[int(off_v3[0]) + 11 * 6:int(off_v3[0]) + 11 * 6 + 6] = g[
        int(off_orig[0]) + n_in * 6:int(off_orig[0]) + n_in * 6 + 6
    ]
    # Capa 2: idéntica (6 -> 2).
    nuevo[int(off_v3[1]):] = g[int(off_orig[1]):]
    return nuevo


def expandir_poblacion_a_v3(poblacion) -> np.ndarray:
    """Expande cada genoma de una población v1 (N, 68) o v2 (N, 80) a v3 (N, 86)."""
    pob = np.asarray(poblacion, dtype=np.float64)
    if pob.ndim != 2 or pob.shape[1] not in (N_PARAMETROS_V1, N_PARAMETROS_V2):
        raise ValueError(
            "Población para expandir a v3 debe ser 2D con 68 u 80 columnas, recibido %s."
            % (pob.shape,)
        )
    return np.array([expandir_genoma_a_v3(g) for g in pob], dtype=np.float64)


class Coches(Ambiente):
    """Ambiente de conducción 2D en circuito cerrado, observación v4.

    La red neuronal recibe 7 distancias de rayo normalizadas hacia los muros,
    la velocidad normalizada, el viento en el auto descompuesto en el marco
    del coche (longitudinal y lateral) y el combustible normalizado
    ``F / F_max``, más las distancias a los vecinos delantero y trasero.
    Son 13 entradas para la red ``13 -> 6 -> 2`` de 98 parámetros.
    Produce 2 salidas lineales que ``accion_desde_salida`` transforma mediante
    ``tanh`` (dirección) y ``sigmoid`` (velocidad objetivo, con reversa hasta
    ``v_rev``).

    Modos anteriores:
        - v3 (``trafico_en_obs=False``): 11 entradas y 86 parámetros.
        - v2 (``combustible_en_obs=False``): 10 entradas, ``10 -> 6 -> 2`` = 80
          parámetros.
        - v1 legacy (``legacy=True`` o ``viento_en_obs=False`` + ``reversa=False``
          + ``combustible_en_obs=False``): 8 entradas, ``8 -> 6 -> 2`` = 68
          parámetros y mapeo de velocidad ``[v_min, v_max]``.

    La física de combustible, masa (``m = m_base + F``, con ``a = F / m`` de modo
    que mayor masa implica menor aceleración y frenada) y desgaste de llantas
    aplica en todos los modos (incluido legacy); solo la entrada de combustible
    en la observación es opcional.

    Pits (v3, 2026-11-30): carril paralelo a la recta de meta (``s`` en
    ``[L-50, 50]``, box en ``s=0``), límite 60 km/h, parada con repostaje
    por caudal (12 kg/s) + cambio de llantas (2.5 s, ``W -> 1.0``) +
    reparación proporcional al daño, decisión por reglas (``F < 30 kg`` o
    ``W < 0.6`` o ``D >= 0.7``) cerca de la entrada. Daño ``D`` en ``[0, 1]``
    por choques (proporcional a ``m·|Δv|``), degrada frenado, giro y
    velocidad máxima; ``D >= 1.0`` retira el auto. Solo compuesto medio.
    """

    nombre: str = "coches"
    n_entradas: int = 13
    capas: list[int] = [13, 6, 2]
    G: float = 9.81
    # Reversa: velocidad objetivo mínima en m/s (lenta, como un auto real).
    V_REV_DEFECTO: float = -3.0
    # Arrastre aerodinámico: a = -k_arrastre * |v_rel| * (v_rel . u).
    K_ARRASTRE_DEFECTO: float = 0.002  # 1/m
    # Fracción del viento lateral que desplaza el auto de lado por paso.
    FACTOR_VIENTO_LATERAL_DEFECTO: float = 0.3
    # Referencia para normalizar las entradas de viento (m/s).
    VIENTO_REF_DEFECTO: float = 10.0
    # Combustible, masa y desgaste de llantas (valores calibrados para ~5
    # vueltas de Mónaco por depósito y W ≈ 0.85-0.95 tras 1 vuelta).
    F_MAX_DEFECTO: float = 120.0  # kg (antes 65: stint 2.7 vueltas)
    M_BASE_DEFECTO: float = 700.0  # kg (masa en vacío m_ref)
    C0_DEFECTO: float = 0.05  # kg/s
    C1_DEFECTO: float = 0.3  # kg/s
    C2_DEFECTO: float = 0.002  # kg·s/m²
    K_RODADURA_DEFECTO: float = 0.015  # adimensional (~0.15 m/s² sin combustible)
    K_DESGASTE_DEFECTO: float = 0.002  # 1/s
    K_COMP_DEFECTO: float = 1.0  # compuesto medio por defecto
    MU_COMPUESTO_DEFECTO: float = 1.0  # agarre normalizado del compuesto
    # Pits (v3, 2026-11-30): carril paralelo a la recta de meta, límite de
    # velocidad F1 (60 km/h), parada con recarga por caudal + cambio de
    # llantas, decisión por umbrales (sin IA estratega: el «muro» con
    # árboles de decisión es v3). Stint ~5 vueltas en Mónaco.
    PIT_V_MAX_DEFECTO: float = 60.0 / 3.6  # 16.666... m/s (60 km/h)
    PIT_CAUDAL_DEFECTO: float = 12.0  # kg/s de recarga de combustible
    PIT_TIEMPO_LLANTAS_DEFECTO: float = 2.5  # s, cambio de llantas (W -> 1.0)
    PIT_LONG_ENTRADA_DEFECTO: float = 50.0  # m de carril antes de s=0
    PIT_LONG_SALIDA_DEFECTO: float = 50.0  # m de carril después de s=0
    PIT_SEMIANCHO_DEFECTO: float = 3.0  # m, semiancho del carril de pits
    PIT_SEPARACION_DEFECTO: float = 1.0  # m entre muro principal y carril
    PIT_UMBRAL_DESGASTE_DEFECTO: float = PITS_DEFECTO.pit_umbral_desgaste  # W < 0.6 -> parar por llantas
    PIT_CONSUMO_VUELTA_DEFECTO: float = PITS_DEFECTO.pit_consumo_vuelta  # kg/vuelta estimado (Mónaco)
    PIT_MARGEN_COMBUSTIBLE_DEFECTO: float = PITS_DEFECTO.pit_margen_combustible  # kg extra sobre 1 vuelta
    PIT_VENTANA_DECISION_DEFECTO: float = PITS_DEFECTO.pit_ventana_decision  # m antes de la entrada
    # Daño por choques (v3, 2026-11-30): D en [0, 1], proporcional al
    # momento transferido m·|Δv|; degrada frenado, giro y v_max; D >= 0.7
    # parada obligada, D >= 1.0 retiro. Reparación proporcional al daño.
    DANO_K_DEFECTO: float = 0.5  # ΔD = k_dano·(m·|Δv|)/(m_ref·v_max)
    DANO_K_FUGA_DEFECTO: float = 0.1  # ΔF = -k_fuga·ΔD·F (fuga por choque)
    DANO_K_REP_DEFECTO: float = 10.0  # s de reparación por D = 1.0
    DANO_UMBRAL_PARADA_DEFECTO: float = PITS_DEFECTO.d_umbral_parada  # D >= 0.7 -> parada obligada
    DANO_UMBRAL_RETIRO_DEFECTO: float = 1.0  # D >= 1.0 -> retiro (DNF)
    DANO_DEGRADA_FRENO_DEFECTO: float = 0.5  # frenado x (1 - 0.5·D)
    DANO_DEGRADA_GIRO_DEFECTO: float = 0.4  # omega_max x (1 - 0.4·D)
    DANO_DEGRADA_VMAX_DEFECTO: float = 0.3  # v_max x (1 - 0.3·D)
    DT: float = 1.0 / 60.0
    ANGULOS_RAYOS_DEG: tuple[float, ...] = (
        -85.0,
        -50.0,
        -22.0,
        0.0,
        22.0,
        50.0,
        85.0,
    )

    # Hitbox rectángulo orientado (OBB) — decisión de Francisco (2026-11-30):
    # el auto es largo y angosto y la figura debe seguir su forma (no círculos).
    LARGO_AUTO: float = _LARGO_AUTO
    ANCHO_AUTO: float = _ANCHO_AUTO
    # Ventana de segmentos de muro comprobados a cada lado del índice
    # proyectado (en cada muro): ±10 segmentos cubren ~±32 m de arco en la
    # pista por defecto (segmentos de 1.05–5.73 m), frente a los ~8.4 m que
    # como máximo necesita el OBB (semidiagonal 2.7 m + segmento más largo
    # 5.73 m); margen ~4x. La horquilla más cerrada (radio 16 m) separa sus
    # dos brazos 32 m, así que ningún segmento lejano puede tocar el auto.
    VENTANA_MUROS: int = 10
    # Penalización PROVISIONAL por choque entre autos en aptitud(): 50 puntos
    # por choque, hasta que Francisco fije los coeficientes a, b, c, d de
    # F = a·progreso + b·adelantamientos + c·victoria − d·choques.
    PENALIZACION_CHOQUE: float = ENGINE_DEFECTO.coef_d

    def __init__(
        self,
        pista: Pista | None = None,
        v_max: float = 25.0,
        v_min: float = 2.0,
        omega_max: float = 2.2,
        a_lat_max: float = 18.0,
        tau_acel: float = 0.6,
        tau_freno: float = 0.35,
        stall_pasos: int = ENGINE_DEFECTO.stall_pasos,
        stall_avance_min: float = ENGINE_DEFECTO.stall_avance_min,
        max_pasos: int = 1500,
        bonus_vuelta: float = ENGINE_DEFECTO.bonus_vuelta,
        v_giro_ref: float = 8.0,
        viento: CampoViento | None = None,
        semilla_viento: int | None = None,
        clima: dict | None = None,
        clave_clima: str | None = None,
        semilla_clima: int | None = None,
        semilla_ruido: int | None = None,
        viento_en_obs: bool = True,
        reversa: bool = True,
        v_rev: float = V_REV_DEFECTO,
        k_arrastre: float = K_ARRASTRE_DEFECTO,
        factor_viento_lateral: float = FACTOR_VIENTO_LATERAL_DEFECTO,
        viento_ref: float = VIENTO_REF_DEFECTO,
        legacy: bool = False,
        combustible_en_obs: bool = True,
        F_max: float = F_MAX_DEFECTO,
        m_base: float = M_BASE_DEFECTO,
        c0: float = C0_DEFECTO,
        c1: float = C1_DEFECTO,
        c2: float = C2_DEFECTO,
        k_rodadura: float = K_RODADURA_DEFECTO,
        k_desgaste: float = K_DESGASTE_DEFECTO,
        k_comp: float = K_COMP_DEFECTO,
        mu_compuesto: float = MU_COMPUESTO_DEFECTO,
        pit_v_max: float = PIT_V_MAX_DEFECTO,
        pit_caudal: float = PIT_CAUDAL_DEFECTO,
        pit_tiempo_llantas: float = PIT_TIEMPO_LLANTAS_DEFECTO,
        pit_long_entrada: float = PIT_LONG_ENTRADA_DEFECTO,
        pit_long_salida: float = PIT_LONG_SALIDA_DEFECTO,
        pit_semiancho: float = PIT_SEMIANCHO_DEFECTO,
        pit_separacion: float = PIT_SEPARACION_DEFECTO,
        pit_umbral_desgaste: float = PIT_UMBRAL_DESGASTE_DEFECTO,
        pit_consumo_vuelta: float = PIT_CONSUMO_VUELTA_DEFECTO,
        pit_margen_combustible: float = PIT_MARGEN_COMBUSTIBLE_DEFECTO,
        pit_ventana_decision: float = PIT_VENTANA_DECISION_DEFECTO,
        k_dano: float = DANO_K_DEFECTO,
        k_fuga: float = DANO_K_FUGA_DEFECTO,
        k_rep: float = DANO_K_REP_DEFECTO,
        d_umbral_parada: float = DANO_UMBRAL_PARADA_DEFECTO,
        d_umbral_retiro: float = DANO_UMBRAL_RETIRO_DEFECTO,
        d_degrada_freno: float = DANO_DEGRADA_FRENO_DEFECTO,
        d_degrada_giro: float = DANO_DEGRADA_GIRO_DEFECTO,
        d_degrada_vmax: float = DANO_DEGRADA_VMAX_DEFECTO,
        pits_activo: bool = True,
        trafico_en_obs: bool = True,
        *,
        n_oculta: int = ENGINE_DEFECTO.n_oculta,
        gas_objetivo_frac: float = PITS_DEFECTO.gas_objetivo_frac,
        cambio_ruedas: bool = PITS_DEFECTO.cambio_ruedas,
        reparar_en_parada: bool = PITS_DEFECTO.reparar_en_parada,
        coef_a: float = ENGINE_DEFECTO.coef_a,
        coef_b: float = ENGINE_DEFECTO.coef_b,
        coef_c: float = ENGINE_DEFECTO.coef_c,
        coef_d: float = ENGINE_DEFECTO.coef_d,
    ) -> None:
        """Inicializa el ambiente de coches y precalcula los muros de la pista.

        Args:
            pista: Circuito cerrado sobre el cual conduce el agente. Si es
                ``None``, se utiliza ``pista_por_defecto()``.
            n_oculta: Neuronas en la capa oculta.
            gas_objetivo_frac: Fracción de la capacidad que se busca al repostar.
            cambio_ruedas: Si es True, se cambian ruedas en cada parada.
            reparar_en_parada: Si es True, se repara el daño durante la parada.
            coef_a: Peso del progreso en metros.
            coef_b: Puntos por adelantamiento en un heat.
            coef_c: Puntos por victoria en un heat.
            coef_d: Puntos que se descuentan por choque.
            v_max: Velocidad máxima alcanzable en m/s.
            v_min: Velocidad mínima permitida en m/s.
            omega_max: Velocidad angular máxima de giro en rad/s.
            a_lat_max: Aceleración lateral máxima por adherencia en m/s².
            tau_acel: Constante de tiempo de aceleración de primer orden en s.
            tau_freno: Constante de tiempo de frenado de primer orden en s.
            stall_pasos: Pasos consecutivos sin avance mínimo para declarar
                estancamiento.
            stall_avance_min: Avance mínimo en metros requerido para reiniciar
                el contador de estancamiento.
            max_pasos: Límite de pasos por episodio.
            bonus_vuelta: Bonificación de aptitud por cada vuelta completada.
            v_giro_ref: Velocidad de referencia de la atenuación de giro en
                m/s; por debajo de ella el giro se atenúa linealmente.
            viento: Campo de viento compartido (``CampoViento``) o ``None``
                (sin viento; las entradas de viento de la observación
                quedan en su valor neutro 0.5).
            semilla_viento: Semilla para crear el campo de viento si no se
                pasa ``viento`` explícito.
            clima: Dict de clima como el de ``muestra_clima`` (claves
                ``precipitacion_mm_h``, ``nieve_mm_h``, ``viento_m_s`` y
                ``viento_direccion_grados``); si se pasa, el agarre se
                multiplica por ``factor_mu_clima`` y los rayos sufren
                ruido (lluvia) y pérdida de alcance (nieve). Sin clima el
                factor es 1.0 y no hay ruido: comportamiento idéntico al
                anterior.
            clave_clima: Clave de pista (una de las 24 de F1) para
                muestrear el clima con ``muestra_clima``; solo se usa si
                no se pasa ``clima`` explícito.
            semilla_clima: Semilla para ``muestra_clima`` (si se pasa
                ``clave_clima``) y para el campo de viento derivado del
                clima; por defecto 42.
            semilla_ruido: Base de la semilla de ruido de los rayos, propia
                de este auto; se mezcla con la semilla del episodio en
                ``reset`` para que cada auto tenga su propio stream de
                ruido aunque todos reseteen con la misma semilla (como en
                ``Carrera``); por defecto 0.
            viento_en_obs: Si es ``True`` (v2) la observación lleva 2
                entradas de viento y la red es 10 -> 6 -> 2 (80 parámetros);
                si es ``False`` (v1) son 8 entradas y 8 -> 6 -> 2 (68).
            reversa: Si es ``True`` (v2) la velocidad objetivo llega hasta
                ``v_rev`` y el giro se invierte en reversa; si es ``False``
                el mapeo es el original ``[v_min, v_max]``.
            v_rev: Velocidad objetivo mínima en reversa en m/s (negativa).
            k_arrastre: Coeficiente de arrastre aerodinámico en 1/m.
            factor_viento_lateral: Fracción del viento lateral que
                desplaza el auto de lado (0 = sin empuje lateral).
            viento_ref: Velocidad de viento de referencia en m/s para
                normalizar las entradas de viento a ``[0, 1]``.
            legacy: Atajo a ``viento_en_obs=False`` + ``reversa=False`` +
                ``combustible_en_obs=False`` + sin viento (observación v1, red
                8 -> 6 -> 2, 68 parámetros).
            combustible_en_obs: Si es ``True`` (v3) la observación incluye
                ``F / F_max`` (11 entradas, 86 parámetros); si es ``False`` (v2)
                mantiene 10 entradas (80 parámetros).
            F_max: Capacidad máxima del depósito de combustible en kg.
            m_base: Masa en vacío del coche ``m_ref`` en kg.
            c0: Consumo base en ralentí en kg/s.
            c1: Coeficiente de consumo por fracción de acelerador en kg/s.
            c2: Coeficiente de consumo aerodinámico en kg·s/m².
            k_rodadura: Resistencia adicional a la rodadura sin combustible
                (adimensional; deceleración ``k_rodadura * g``).
            k_desgaste: Tasa base de desgaste de llantas en 1/s.
            k_comp: Multiplicador de desgaste según compuesto (1.0 = medio).
            mu_compuesto: Coeficiente de agarre normalizado del compuesto.
            pit_v_max: Límite de velocidad en el carril de pits en m/s (60 km/h).
            pit_caudal: Caudal de recarga de combustible en kg/s.
            pit_tiempo_llantas: Tiempo fijo de cambio de llantas en s (W -> 1.0).
            pit_long_entrada: Metros de carril antes de s=0 (entrada en L - ese valor).
            pit_long_salida: Metros de carril después de s=0.
            pit_semiancho: Semiancho del carril de pits en m.
            pit_separacion: Separación entre el muro principal y el carril en m.
            pit_umbral_desgaste: W por debajo del cual se decide parar por llantas.
            pit_consumo_vuelta: Consumo estimado por vuelta en kg (umbral de F).
            pit_margen_combustible: Margen extra en kg sobre 1 vuelta (umbral de F).
            pit_ventana_decision: Metros antes de la entrada en los que se decide parar.
            k_dano: Coeficiente de daño por choque (ΔD por momento transferido).
            k_fuga: Coeficiente de fuga de combustible por choque.
            k_rep: Segundos de reparación por D = 1.0.
            d_umbral_parada: D a partir del cual la parada es obligada.
            d_umbral_retiro: D a partir del cual el auto se retira (DNF).
            d_degrada_freno: Fracción de frenado que se pierde con D = 1.0.
            d_degrada_giro: Fracción de omega_max que se pierde con D = 1.0.
            d_degrada_vmax: Fracción de v_max que se pierde con D = 1.0.
            trafico_en_obs: Añade dos distancias normalizadas a la observación
                con combustible. False conserva la observación v3.
            pits_activo: Si es False, el subsistema de pits está
                apagado: paso() no entra solo a pits, registrar_dano()
                no acumula daño ni fuga y entrar_pits() no entra (el
                auto se comporta como antes de v3; la flota, que no
                modela pits ni daño, lo usa para la equivalencia).
        """
        if legacy:
            viento_en_obs = False
            reversa = False
            combustible_en_obs = False
            viento = None
            semilla_viento = None
            clima = None
            clave_clima = None
            semilla_clima = None
        if combustible_en_obs and not viento_en_obs:
            raise ValueError(
                "Combinación no soportada (viento_en_obs=False, combustible_en_obs=True): "
                "solo se soportan 8, 10 y 11 entradas."
            )
        self.pista: Pista = pista if pista is not None else pista_por_defecto()
        self.v_max: float = float(v_max)
        self.v_min: float = float(v_min)
        self.omega_max: float = float(omega_max)
        self.a_lat_max: float = float(a_lat_max)
        self.tau_acel: float = float(tau_acel)
        self.tau_freno: float = float(tau_freno)
        self.stall_pasos: int = int(stall_pasos)
        self.stall_avance_min: float = float(stall_avance_min)
        self.max_pasos: int = int(max_pasos)
        self.bonus_vuelta: float = float(bonus_vuelta)
        self.v_giro_ref: float = float(v_giro_ref)

        # Clima: el dict explícito manda; si solo hay clave se muestrea.
        if clima is None and clave_clima is not None:
            clima = muestra_clima(
                str(clave_clima),
                int(semilla_clima) if semilla_clima is not None else 42,
            )
        self.clima: dict | None = dict(clima) if clima is not None else None
        self.precipitacion_mm_h: float = (
            float(clima.get("precipitacion_mm_h", 0.0))
            if clima is not None
            else 0.0
        )
        self.nieve_mm_h: float = (
            float(clima.get("nieve_mm_h", 0.0)) if clima is not None else 0.0
        )
        self._factor_mu_clima: float = (
            float(factor_mu_clima(self.precipitacion_mm_h, self.nieve_mm_h))
            if clima is not None
            else 1.0
        )
        self.semilla_ruido: int = (
            int(semilla_ruido) if semilla_ruido is not None else 0
        )
        self._semilla_episodio: int = 0

        # Viento derivado del clima: si no hay campo explícito y el clima
        # trae magnitud + dirección predominante, el campo base es ese
        # viento (conversión meteorológica → vector en vector_viento_base).
        # Un `viento` explícito siempre manda sobre el viento del clima
        # (la precipitación/nieve del clima se sigue aplicando).
        if viento is None and clima is not None:
            viento_m_s = clima.get("viento_m_s")
            viento_dir = clima.get("viento_direccion_grados")
            if viento_m_s is not None and viento_dir is not None:
                if semilla_clima is not None:
                    semilla_campo = int(semilla_clima)
                elif semilla_viento is not None:
                    semilla_campo = int(semilla_viento)
                else:
                    semilla_campo = 42
                viento = CampoViento(
                    semilla_campo,
                    base=vector_viento_base(
                        float(viento_m_s), float(viento_dir)
                    ),
                )
        if viento is None and semilla_viento is not None:
            viento = CampoViento(int(semilla_viento))
        self.viento: CampoViento | None = viento
        self.viento_en_obs: bool = bool(viento_en_obs)
        self.reversa: bool = bool(reversa)
        self.v_rev: float = float(v_rev)
        self.k_arrastre: float = float(k_arrastre)
        self.factor_viento_lateral: float = float(factor_viento_lateral)
        self.viento_ref: float = float(viento_ref)
        self.combustible_en_obs: bool = bool(combustible_en_obs)
        self.F_max: float = float(F_max)
        self.m_base: float = float(m_base)
        self.c0: float = float(c0)
        self.c1: float = float(c1)
        self.c2: float = float(c2)
        self.k_rodadura: float = float(k_rodadura)
        self.k_desgaste: float = float(k_desgaste)
        self.k_comp: float = float(k_comp)
        self.mu_compuesto: float = float(mu_compuesto)
        self.pit_v_max: float = float(pit_v_max)
        self.pit_caudal: float = float(pit_caudal)
        self.pit_tiempo_llantas: float = float(pit_tiempo_llantas)
        self.pit_long_entrada: float = float(pit_long_entrada)
        self.pit_long_salida: float = float(pit_long_salida)
        self.pit_semiancho: float = float(pit_semiancho)
        self.pit_separacion: float = float(pit_separacion)
        self.pit_umbral_desgaste: float = float(pit_umbral_desgaste)
        self.pit_consumo_vuelta: float = float(pit_consumo_vuelta)
        self.pit_margen_combustible: float = float(pit_margen_combustible)
        self.pit_ventana_decision: float = float(pit_ventana_decision)
        self.k_dano: float = float(k_dano)
        self.k_fuga: float = float(k_fuga)
        self.k_rep: float = float(k_rep)
        self.d_umbral_parada: float = float(d_umbral_parada)
        self.d_umbral_retiro: float = float(d_umbral_retiro)
        self.d_degrada_freno: float = float(d_degrada_freno)
        self.d_degrada_giro: float = float(d_degrada_giro)
        self.d_degrada_vmax: float = float(d_degrada_vmax)
        self.pits_activo: bool = bool(pits_activo)
        # Geometría del carril de pits (válida para cualquier pista: se
        # deriva solo de longitud_total, semiancho y s=0).
        self.pit_offset: float = (
            self.pista.semiancho + self.pit_separacion + self.pit_semiancho
        )
        self.pit_entrada_s: float = (
            self.pista.longitud_total - self.pit_long_entrada
        ) % self.pista.longitud_total
        self.pit_salida_s: float = float(self.pit_long_salida)
        self.pit_box_s: float = 0.0
        self.pit_longitud_total: float = (
            self.pit_long_entrada + self.pit_long_salida
        )
        self.pit_box_progreso: float = float(self.pit_long_entrada)
        self.trafico_en_obs = bool(trafico_en_obs and self.combustible_en_obs)
        self.n_entradas: int = (
            8
            + (2 if self.viento_en_obs else 0)
            + (1 if self.combustible_en_obs else 0)
            + (2 if self.trafico_en_obs else 0)
        )
        validar_tope(n_oculta)
        if n_oculta not in ANCHOS_OCULTOS:
            raise ValueError(f"n_oculta debe pertenecer a {ANCHOS_OCULTOS}.")
        self.capas = [self.n_entradas, n_oculta, 2]
        self.configurar_estrategia(
            None, {
                "gas_objetivo_frac": gas_objetivo_frac,
                "cambio_ruedas": cambio_ruedas,
                "reparar_en_parada": reparar_en_parada,
            }, validar_pits=False,
        )
        self.coef_a, self.coef_b, self.coef_c = coef_a, coef_b, coef_c
        if coef_d != ENGINE_DEFECTO.coef_d:
            self.PENALIZACION_CHOQUE = coef_d
        self._viento_actual: np.ndarray = np.zeros(2, dtype=np.float64)

        # Atenuación del viento en el túnel de Mónaco (s = 331.31 -> 418.31
        # en curvas_monaco): el campo se multiplica por factor_tunel ahí.
        if self.viento is not None:
            hitos = dict(getattr(self.pista, "curvas_monaco", ()) or ())
            if "Túnel" in hitos:
                nombres = [n for n, _ in getattr(self.pista, "curvas_monaco")]
                idx = nombres.index("Túnel")
                s_ini = float(hitos["Túnel"])
                s_fin = (
                    float(hitos[nombres[idx + 1]])
                    if idx + 1 < len(nombres)
                    else float(self.pista.longitud_total)
                )
                # Copia del campo: fijar el tunel aqui mutaria la
                # instancia externa si el llamador la reutiliza en otra
                # pista (o la vista la usa para dibujar el viento).
                self.viento = self.viento.copiar()
                self.viento.fijar_tunel(s_ini, s_fin)

        self.r_max: float = R_MAX_FACTOR * 2.0 * self.pista.semiancho
        self.segmentos_muro: np.ndarray = self.pista.muros()
        self._n_segmentos_muro: int = self.segmentos_muro.shape[0] // 2
        self.angulos_rayos_rad: np.ndarray = np.deg2rad(
            np.array(self.ANGULOS_RAYOS_DEG, dtype=np.float64)
        )

        super().__init__()
        # Salida lineal: tanh (dirección) y sigmoid (velocidad) se aplican en
        # accion_desde_salida para permitir dos activaciones distintas.
        self.red = Red(self.capas, activaciones=["tanh", "lineal"])

        self._rng: np.random.Generator | None = None
        # Estadísticas acumuladas del sphere tracing (pasos de marcha,
        # fallbacks a intersección directa y rayos lanzados) desde la
        # creación del ambiente; no se reinician en reset().
        self.estadisticas_rayos: dict[str, int] = {
            "pasos": 0,
            "fallbacks": 0,
            "rayos": 0,
        }
        self.reset()

    def configurar_estrategia(
        self, n_oculta: int | None, pits: dict | None, *, validar_pits: bool = True,
    ) -> None:
        """Aplica el ancho oculto y las opciones del muro antes de evaluar.

        Si n_oculta es None se conserva la red. Pits contiene los campos
        que se modifican. Validar_pits permite conservar los umbrales
        históricos del constructor. Devuelve None.
        """
        if pits is not None:
            if validar_pits:
                HiperparametrosPits(**pits)
            for nombre, valor in pits.items():
                setattr(self, nombre, valor)
        if n_oculta is not None:
            validar_tope(n_oculta)
            if n_oculta not in ANCHOS_OCULTOS:
                raise ValueError(f"n_oculta debe pertenecer a {ANCHOS_OCULTOS}.")
            self.capas = [self.n_entradas, n_oculta, 2]
            self.red = Red(self.capas, activaciones=["tanh", "lineal"])

    def reset(self, seed: int | None = None) -> None:
        """Coloca el coche en la salida y reinicia su estado, incluido el tráfico.

        El parámetro ``seed`` no aleatoriza la salida (la posición y rumbo
        iniciales son siempre deterministas en ``s = 0``); se conserva por
        compatibilidad con la interfaz ``Ambiente`` y, si se proporciona,
        inicializa ``self._rng`` para uso futuro.

        Args:
            seed: Semilla opcional para crear ``self._rng``.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._semilla_episodio = int(seed)
        else:
            # Sin semilla no se hereda la del episodio anterior: el ruido
            # de lluvia vuelve a la semilla 0.
            self._semilla_episodio = 0

        x, y, tangente = self.pista.punto_en(0.0)
        self.x: float = x
        self.y: float = y
        self.posicion: tuple[float, float] = (x, y)
        self.rumbo: float = tangente
        self.v: float = self.v_min

        self.s_total: float = 0.0
        self.s_max: float = 0.0
        self.vueltas: int = 0
        self.pasos: int = 0

        self.v_max_alcanzada: float = self.v_min
        self.t_v_max: float | None = None
        self.t_frenada: float | None = None

        self.chocado: bool = False
        self.n_choques: int = 0
        self.estancado: bool = False
        self.combustible: float = float(self.F_max)
        self.desgaste: float = 1.0
        self.en_pits: bool = False
        self.en_parada: bool = False
        self._parada_fase: str | None = None  # "reparacion" | "repostaje" | "llantas" | None
        self._parada_t_llantas: float = 0.0
        self._parada_t_reparacion: float = 0.0
        self._parada_F_objetivo: float = float(self.F_max)
        self.paradas_pits: int = 0
        self.tiempo_paradas: float = 0.0
        self._parada_realizada: bool = False
        self._pits_recorrido: float = 0.0
        self.dano: float = 0.0
        self.retirado: bool = False

        self.otros: list[tuple[float, float, bool]] = []
        self._trafico_observado: tuple[float, float, float] | None = None
        self._s_ultimo: float = 0.0
        self._pasos_sin_avance: int = 0
        self._t_95: float | None = None
        self._viento_actual = np.zeros(2, dtype=np.float64)
        # Acotado por max_pasos (<= 1500 flotantes por episodio con los defaults).
        self._hist_v: list[float] = []
        self._idx_95: int = 0

    def _viento_en_coche(self) -> np.ndarray:
        """Viento actual en el auto, con atenuación de túnel por ``s``.

        Usa la ``s`` proyectada del último paso (``_s_ultimo``) para el
        factor de túnel y el tiempo ``pasos * DT``. Sin campo de viento
        devuelve ``(0, 0)``.

        Returns:
            Arreglo ``float64`` de forma ``(2,)`` con ``(wx, wy)`` en m/s.
        """
        if self.viento is None:
            return np.zeros(2, dtype=np.float64)
        t = self.pasos * self.DT
        w = self.viento.viento_en_con_s(self.x, self.y, t, self._s_ultimo)
        self._viento_actual = np.array(w, dtype=np.float64, copy=True)
        return self._viento_actual

    def viento_actual(self) -> np.ndarray:
        """Viento ``(wx, wy)`` en m/s en la posición actual del auto."""
        return np.array(self._viento_en_coche(), dtype=np.float64, copy=True)

    def _semilla_ruido_episodio(self) -> int:
        """Semilla de ruido del episodio actual.

        Mezcla la semilla del episodio (fijada en ``reset``) con la base
        propia del auto (``semilla_ruido``): cada auto tiene su propio
        stream de ruido aunque todos reseteen con la misma semilla, y dos
        episodios con la misma semilla reproducen el mismo ruido.
        """
        return (int(self._semilla_episodio) * 1000003 + int(self.semilla_ruido)) % (
            2**63
        )

    def mu_efectivo(self) -> float:
        """Agarre efectivo actual: ``mu_compuesto * (0.5 + 0.5 * W) * factor_clima``.

        Sin clima ``factor_clima`` es 1.0 y el valor es el de antes.
        """
        f_w = 0.5 + 0.5 * self.desgaste
        return float(self.mu_compuesto * f_w * self._factor_mu_clima)

    # ---- Carril de pits ----
    def pit_progreso(self, s: float) -> float:
        """Metros recorridos dentro del carril desde su entrada (``s`` dada)."""
        return (float(s) - self.pit_entrada_s) % self.pista.longitud_total

    def en_ventana_pits(self, s: float | None = None) -> bool:
        """Indica si la ``s`` dada (o la actual) cae dentro del carril."""
        if s is None:
            s = self._s_ultimo
        return self.pit_progreso(s) <= self.pit_longitud_total

    def punto_en_pits(self, s: float) -> tuple[float, float, float]:
        """Posición y rumbo del carril de pits a longitud de arco ``s``.

        Es el punto de la línea central desplazado ``pit_offset`` a la
        izquierda (normal izquierda de la tangente). La ``s`` se envuelve
        módulo la longitud total, como en ``Pista.punto_en``.
        """
        x, y, ang = self.pista.punto_en(s)
        nx, ny = -math.sin(ang), math.cos(ang)
        return x + self.pit_offset * nx, y + self.pit_offset * ny, ang

    def distancia_a_entrada_pits(self, s: float | None = None) -> float:
        """Metros por recorrer hasta la entrada de pits desde ``s``."""
        if s is None:
            s = self._s_ultimo
        return (self.pit_entrada_s - float(s)) % self.pista.longitud_total

    def cerca_entrada_pits(self, s: float | None = None) -> bool:
        """Indica si el auto está a ``pit_ventana_decision`` de la entrada."""
        return self.distancia_a_entrada_pits(s) <= self.pit_ventana_decision

    def debe_parar(self) -> bool:
        """Regla de parada: F < 1 vuelta + margen, W < umbral, o D >= 0.7."""
        return bool(
            self.combustible
            < self.pit_consumo_vuelta + self.pit_margen_combustible
            or self.desgaste < self.pit_umbral_desgaste
            or self.dano >= self.d_umbral_parada
        )

    def decidir_pits(self) -> bool:
        """Decide entrar a pits: si ``debe_parar`` y el auto está en zona de
        decisión — a ``pit_ventana_decision`` antes de la entrada, o ya
        dentro del carril antes del box (p. ej. colocado a 40 m de la meta,
        10 m dentro del carril). Pasado el box ya no se entra esta vuelta."""
        if not self.pits_activo:
            return False
        en_zona = self.cerca_entrada_pits() or (
            self.en_ventana_pits()
            and self.pit_progreso(self._s_ultimo) <= self.pit_box_progreso
        )
        return bool(not self.en_pits and en_zona and self.debe_parar())

    def entrar_pits(self) -> bool:
        """Entra al carril de pits si el auto está en su ventana y antes del
        box. Devuelve éxito.

        El recorrido inicial es la posición real dentro del carril
        (``pit_progreso``), no 0: entrar a mitad de ventana (p. ej. a 40 m
        de la entrada, 10 m dentro del carril) no debe retrasar el box.
        Pasado el box no se entra: el snap al box lo devolvería atrás.
        """
        if not self.pits_activo:
            return False
        if (
            self.en_pits
            or not self.en_ventana_pits()
            or self.pit_progreso(self._s_ultimo) > self.pit_box_progreso
        ):
            return False
        self.en_pits = True
        self._parada_realizada = False
        self._pits_recorrido = self.pit_progreso(self._s_ultimo)
        return True

    def tiempo_parada_estimado(self, F_objetivo: float | None = None) -> float:
        """Devuelve los segundos de servicio para F_objetivo en kg.

        Si se omite el objetivo se usa la estrategia y no se extrae combustible.
        """
        objetivo = float(self.F_max * self.gas_objetivo_frac if F_objetivo is None else F_objetivo)
        objetivo = min(max(objetivo, self.combustible), self.F_max)
        return (
            (self.k_rep * self.dano if self.reparar_en_parada else 0.0)
            + max(0.0, objetivo - self.combustible) / self.pit_caudal
            + (self.pit_tiempo_llantas if self.cambio_ruedas else 0.0)
        )

    def iniciar_parada(self, F_objetivo: float | None = None) -> float:
        """Inicia el servicio y devuelve su duración estimada en segundos.

        F_objetivo permite indicar un objetivo en kg. Se omiten las fases
        deshabilitadas y se conserva el combustible que excede el objetivo.
        """
        objetivo = float(self.F_max * self.gas_objetivo_frac if F_objetivo is None else F_objetivo)
        objetivo = min(max(objetivo, self.combustible), self.F_max)
        self._parada_F_objetivo = objetivo
        self.en_parada = True
        self.v = 0.0
        self._parada_t_reparacion = self.k_rep * self.dano if self.reparar_en_parada else 0.0
        self._parada_t_llantas = self.pit_tiempo_llantas if self.cambio_ruedas else 0.0
        if self._parada_t_reparacion > 0.0:
            self._parada_fase = "reparacion"
        else:
            self._continuar_parada()
        return self.tiempo_parada_estimado(objetivo)

    def _continuar_parada(self) -> None:
        """Selecciona la fase posterior a la reparación o recarga. Devuelve None."""
        if self.combustible < self._parada_F_objetivo - 1e-9:
            self._parada_fase = "repostaje"
        elif self.cambio_ruedas:
            self._parada_fase = "llantas"
        else:
            self._terminar_parada()

    def _terminar_parada(self) -> None:
        """Cierra el servicio y registra una parada completada. Devuelve None."""
        self.en_parada = False
        self._parada_fase = None
        self.paradas_pits += 1

    def estado_pits(self) -> dict[str, Any]:
        """Estado del sistema de pits (para telemetría y depuración)."""
        return {
            "en_pits": bool(self.en_pits),
            "en_parada": bool(self.en_parada),
            "parada_fase": self._parada_fase,
            "paradas_pits": int(self.paradas_pits),
            "tiempo_paradas": float(self.tiempo_paradas),
            "F_objetivo_parada": float(self._parada_F_objetivo),
            "pits_recorrido": float(self._pits_recorrido),
            "dano": float(self.dano),
            "retirado": bool(self.retirado),
        }

    def _paso_parada(self) -> None:
        """Avanza un paso DT de parada en el box (sin moverse ni gastar).

        Fase 1 reparación: ``k_rep * D`` segundos y al final D = 0.
        Fase 2 repostaje: F sube a ``pit_caudal`` hasta el objetivo.
        Fase 3 llantas: ``pit_tiempo_llantas`` segundos y al final W = 1.0.
        """
        self.pasos += 1
        self.tiempo_paradas += self.DT
        self.v = 0.0
        self._pasos_sin_avance = 0
        if self._parada_fase == "reparacion":
            self._parada_t_reparacion -= self.DT
            if self._parada_t_reparacion <= 0.0:
                self.dano = 0.0
                self._continuar_parada()
        elif self._parada_fase == "repostaje":
            self.combustible = min(
                self._parada_F_objetivo,
                self.combustible + self.pit_caudal * self.DT,
            )
            if self.combustible >= self._parada_F_objetivo - 1e-9:
                self._continuar_parada()
        elif self._parada_fase == "llantas":
            self._parada_t_llantas -= self.DT
            if self._parada_t_llantas <= 0.0:
                self.desgaste = 1.0
                self._terminar_parada()

    def _accion_pits(
        self, steer: float, v_target: float
    ) -> tuple[float, float]:
        """Acción en el carril: persecución pura + tope de velocidad + box.

        Ignora la dirección de la red y sigue el carril; limita la
        velocidad a ``pit_v_max`` (frena a fondo si va por encima) y
        decelera al acercarse al box. Al llegar (~1 m del box) coloca el
        auto en el box e inicia la parada. Devuelve ``(steer, v_target)``.
        """
        L = self.pista.longitud_total
        s_now = self._s_ultimo
        # Mezcla lateral: 0 -> pit_offset en los primeros 20 m del carril
        # y pit_offset -> 0 en los últimos 20 m (sale sobre la línea central).
        u_entrada = min(1.0, max(0.0, self._pits_recorrido / 20.0))
        u_salida = min(
            1.0,
            max(
                0.0,
                (self._pits_recorrido - (self.pit_longitud_total - 20.0)) / 20.0,
            ),
        )
        offset_ef = self.pit_offset * u_entrada * (1.0 - u_salida)
        s_obj = (s_now + 8.0) % L
        x_obj, y_obj, ang_obj = self.pista.punto_en(s_obj)
        nx, ny = -math.sin(ang_obj), math.cos(ang_obj)
        tx, ty = x_obj + offset_ef * nx, y_obj + offset_ef * ny
        deseado = math.atan2(ty - self.y, tx - self.x)
        err = (deseado - self.rumbo + math.pi) % (2.0 * math.pi) - math.pi
        steer_pit = max(-1.0, min(1.0, 2.0 * err))
        # Velocidad: tope de pits y deceleración al acercarse al box.
        d_box = self.pit_box_progreso - self._pits_recorrido
        if self.v > self.pit_v_max:
            v_pit = 0.0
        else:
            v_pit = min(float(v_target), self.pit_v_max)
            if d_box > 0.0:
                v_pit = min(v_pit, max(0.0, d_box * 0.8))
        # Llegada al box: detener en el box e iniciar la parada.
        if d_box <= 1.0 and not self._parada_realizada:
            bx, by, bang = self.punto_en_pits(self.pit_box_s)
            self.x, self.y = bx, by
            self.posicion = (bx, by)
            self.rumbo = bang
            self.v = 0.0
            self._parada_realizada = True
            # _s_ultimo se deja INTENCIONADAMENTE con su valor anterior
            # (justo antes de la meta): así la sección 5 de paso() cuenta
            # la vuelta cruzada una sola vez al reanudar la marcha.
            self.iniciar_parada()
            return steer_pit, 0.0
        return steer_pit, v_pit

    # ---- Daño por choques ----
    def registrar_dano(self, delta_v: float) -> float:
        """Suma daño por un choque con cambio de velocidad ``|Δv|`` dado.

        ``ΔD = k_dano · (m·|Δv|) / (m_ref·v_max)`` y fuga de combustible
        ``ΔF = -k_fuga · ΔD · F``. Con ``D >= d_umbral_retiro`` el auto se
        retira (DNF: se detiene y queda fuera). Devuelve el ΔD aplicado.
        """
        if not self.pits_activo:
            return 0.0
        if delta_v <= 0.0 or self.retirado:
            return 0.0
        m = self.m_base + self.combustible
        denom = self.m_base * self.v_max
        d_dano = self.k_dano * (m * abs(float(delta_v))) / denom if denom > 0.0 else 0.0
        # Clampar a lo que falta hasta 1.0 ANTES de cobrar la fuga y de
        # devolver: con D = 0.99 y ΔD = 0.59 la fuga se cobra solo sobre
        # el 0.01 aplicado, no sobre 0.59.
        d_dano = min(d_dano, 1.0 - self.dano)
        if d_dano <= 0.0:
            return 0.0
        self.dano = min(1.0, self.dano + d_dano)
        self.combustible = max(
            0.0, self.combustible - self.k_fuga * d_dano * self.combustible
        )
        if self.dano >= self.d_umbral_retiro:
            self.retirado = True
            self.v = 0.0
        return float(d_dano)

    def v_max_efectivo(self) -> float:
        """Velocidad máxima con degradación por daño: ``v_max·(1 − 0.3·D)``."""
        return float(self.v_max * (1.0 - self.d_degrada_vmax * self.dano))

    # ---- Interfaz del muro v1 (fija) ----
    def estado_muro(
        self,
        posicion_carrera: int | None = None,
        dif_primero: float | None = None,
        vueltas_restantes: int | None = None,
    ) -> dict[str, Any]:
        """Las 13 entradas del muro v1 (interfaz fija, 2026-11-30).

        Las entradas de contexto de carrera (posición, diferencia con el
        primero, vueltas restantes) no las conoce el ambiente de un solo
        auto: quedan en ``None`` salvo que se pasen explícitas (las pone
        ``Carrera``). El viento es el actual en el auto (magnitud del
        vector; dirección meteorológica del clima si la hay, si no el
        ángulo del vector). El compuesto es ``"medio"``: el único
        implementado en esta versión.
        """
        w = self._viento_en_coche()
        viento_ms = float(np.hypot(w[0], w[1]))
        if (
            self.clima is not None
            and self.clima.get("viento_direccion_grados") is not None
        ):
            viento_dir = float(self.clima["viento_direccion_grados"])
        elif viento_ms > 0.0:
            viento_dir = float(math.degrees(math.atan2(w[1], w[0])))
        else:
            viento_dir = 0.0
        return {
            "posicion_carrera": posicion_carrera,
            "dif_primero": dif_primero,
            "gas_kg": float(self.combustible),
            "vuelta": int(self.vueltas),
            "vueltas_restantes": vueltas_restantes,
            "viento_ms": viento_ms,
            "viento_direccion_grados": viento_dir,
            "lluvia_mm_h": float(self.precipitacion_mm_h),
            "nieve_mm_h": float(self.nieve_mm_h),
            "dano": float(self.dano),
            "desgaste": float(self.desgaste),
            "compuesto": "medio",
            "distancia_pits_m": float(self.distancia_a_entrada_pits()),
        }

    def decidir_muro(self, estado: dict | None = None) -> dict[str, Any]:
        """Decisión del muro por REGLAS (v3): las 5 salidas del muro v1.

        Las reglas leen el estado vivo del ambiente (``decidir_pits``);
        ``estado`` se acepta por simetría de interfaz: el árbol o la red
        de v3 decidirán solo a partir de él. OJO: la cláusula «ya dentro
        del carril antes del box» NO se puede decidir solo con las 13
        entradas — ``distancia_pits_m`` (distancia hacia adelante hasta
        la entrada) es enorme tanto dentro del carril como lejos de él —
        así que esa parte seguirá leyendo el estado vivo hasta que la
        interfaz lo resuelva. Al parar, devuelve el combustible objetivo y los servicios habilitados
        por la estrategia. El compuesto disponible es medio.
        """
        if estado is None:
            estado = self.estado_muro()
        if not self.decidir_pits():
            return {
                "llamar_pits": False,
                "gas_objetivo_kg": float(self.combustible),
                "tiempo_reparacion_s": 0.0,
                "cambio_ruedas": False,
                "compuesto": "medio",
            }
        return {
            "llamar_pits": True,
            "gas_objetivo_kg": float(self.F_max * self.gas_objetivo_frac),
            "tiempo_reparacion_s": float(self.k_rep * self.dano if self.reparar_en_parada else 0.0),
            "cambio_ruedas": self.cambio_ruedas,
            "compuesto": "medio",
        }

    def _trafico(self) -> tuple[float, float, float]:
        """Devuelve distancias adelante y atrás y la velocidad del vecino delantero.

        Usa las posiciones de los rivales activos en la pista cerrada.
        Sin rivales, ambas distancias son infinitas y la velocidad es cero.
        """
        adelante = atras = math.inf
        velocidad = 0.0
        longitud = self.pista.longitud_total
        for s, v, activo in self.otros:
            if activo:
                delta = s - self._s_ultimo
                distancia = delta % longitud
                if distancia < adelante:
                    adelante, velocidad = distancia, v
                atras = min(atras, -delta % longitud)
        return adelante, atras, velocidad

    def observacion(self) -> np.ndarray:
        """Devuelve la observación normalizada del coche, v4 (13 entradas) por defecto.

        La base v3 (11 entradas) contiene 7 rayos normalizados
        + velocidad normalizada sobre ``[v_rev, v_max]`` + viento longitudinal y
        lateral en el marco del coche (``(W/W_ref + 1)/2``) + combustible
        normalizado ``F / F_max``. V4 añade las distancias circulares a los
        vecinos activos, limitadas a 60 m y divididas por 60.
        v2 (``combustible_en_obs=False``, red 10 -> 6 -> 2 = 80 parámetros)
        omite el combustible; v1 (legacy, 68 parámetros) usa 7 rayos +
        ``v / v_max``.

        Con clima, los 7 rayos llevan ruido de lluvia (determinista por
        semilla de episodio + auto) y se calculan con el alcance efectivo
        reducido por la nieve.

        Los 7 rayos se calculan por sphere tracing sobre la SDF segura de
        la pista (ver ``neuro_engine.rayos``): cada distancia difiere de
        la de la intersección directa en <= 1e-9 m (máx medido 7.6e-13 m
        en 262500 rayos; la cota ~1.5 cm en Mónaco es solo la cota suelta
        sin verificación local); las estadísticas de marcha se acumulan
        en ``estadisticas_rayos``.

        Returns:
            Arreglo ``float64`` 1D de longitud 11 (v3), 10 (v2) u 8 (v1) con
            valores en ``[0, 1]``.
        """
        angulos_abs = self.rumbo + self.angulos_rayos_rad
        # Con nieve el alcance efectivo se reduce (piso 2× semiancho); en
        # seco r_ef es exactamente r_max y no cambia nada.
        r_ef = r_max_efectivo(
            self.r_max, self.pista.semiancho, self.nieve_mm_h
        )
        stats_rayos: dict[str, int] = {}
        distancias = rayos_sphere_tracing(
            self.posicion[0],
            self.posicion[1],
            angulos_abs,
            self.pista.centro,
            self.pista.sdf_margen,
            self.segmentos_muro,
            r_ef,
            stats=stats_rayos,
        )
        self.estadisticas_rayos["pasos"] += stats_rayos["pasos"]
        self.estadisticas_rayos["fallbacks"] += stats_rayos["fallbacks"]
        self.estadisticas_rayos["rayos"] += stats_rayos["rayos"]
        # Ruido de lluvia sobre las distancias, antes de normalizar. La
        # semilla mezcla episodio + auto, así que el ruido es reproducible
        # entre episodios con la misma semilla y distinto por auto.
        if self.precipitacion_mm_h > 0.0:
            semilla_ruido = self._semilla_ruido_episodio()
            for i in range(distancias.shape[0]):
                d_ruido = distancias[i] + ruido_rayo(
                    semilla_ruido,
                    self.pasos,
                    i,
                    self.precipitacion_mm_h,
                )
                distancias[i] = min(max(d_ruido, 0.0), r_ef)

        obs = np.empty(self.n_entradas, dtype=np.float64)
        obs[:7] = np.clip(distancias / r_ef, 0.0, 1.0)
        if self.viento_en_obs:
            obs[7] = float(
                np.clip((self.v - self.v_rev) / (self.v_max - self.v_rev), 0.0, 1.0)
            )
            w = self._viento_en_coche()
            ux, uy = math.cos(self.rumbo), math.sin(self.rumbo)
            nx, ny = -uy, ux
            w_long = float(w[0] * ux + w[1] * uy)
            w_lat = float(w[0] * nx + w[1] * ny)
            obs[8] = float(np.clip((w_long / self.viento_ref + 1.0) / 2.0, 0.0, 1.0))
            obs[9] = float(np.clip((w_lat / self.viento_ref + 1.0) / 2.0, 0.0, 1.0))
            if self.combustible_en_obs:
                frac_f = self.combustible / self.F_max if self.F_max > 0.0 else 0.0
                obs[10] = float(np.clip(frac_f, 0.0, 1.0))
        else:
            obs[7] = float(np.clip(self.v / self.v_max, 0.0, 1.0))
            if self.combustible_en_obs:
                frac_f = self.combustible / self.F_max if self.F_max > 0.0 else 0.0
                obs[8] = float(np.clip(frac_f, 0.0, 1.0))
        self._trafico_observado = self._trafico()
        if self.trafico_en_obs:
            adelante, atras, _ = self._trafico_observado
            obs[11] = min(adelante / ALCANCE_TRAFICO, 1.0)
            obs[12] = min(atras / ALCANCE_TRAFICO, 1.0)
        return obs

    def adaptar_genoma(self, genoma: np.ndarray) -> np.ndarray:
        """Devuelve el genoma de entrada adaptado a la arquitectura de la red.

        Si el genoma ya tiene la longitud de la red actual se devuelve
        tal cual. Al adaptar un genoma a una versión superior, las filas
        nuevas se rellenan con ceros.

        Raises:
            ValueError: Si la longitud no es compatible con la red actual.
        """
        g = np.asarray(genoma, dtype=np.float64)
        if g.ndim == 1 and g.shape[0] == self.red.n_parametros:
            return g
        if self.trafico_en_obs and self.capas[1] == 6 and g.ndim == 1 and g.size in (
            N_PARAMETROS_V1, N_PARAMETROS_V2, N_PARAMETROS_V3
        ):
            return expandir_genoma_a_v4(g)
        if self.capas[1] == 6 and g.ndim == 1 and g.shape[0] == N_PARAMETROS_V1:
            if self.red.n_parametros == N_PARAMETROS_V2:
                return expandir_genoma_legacy(g)
            if self.red.n_parametros == N_PARAMETROS_V3:
                return expandir_genoma_a_v3(g)
        if self.capas[1] == 6 and g.ndim == 1 and g.shape[0] == N_PARAMETROS_V2:
            if self.red.n_parametros == N_PARAMETROS_V3:
                return expandir_genoma_a_v3(g)
        raise ValueError(
            "Genoma de longitud %s incompatible con la red "
            "(%d parámetros)." % (g.shape, self.red.n_parametros)
        )

    def ejecutar_episodio(
        self,
        genoma: np.ndarray,
        max_pasos: int | None = None,
        registrar_trayectoria: bool = False,
        seed: int | None = None,
    ) -> dict:
        """Ejecuta un episodio adaptando antes el genoma (v1 y v2 -> v3 si toca)."""
        return super().ejecutar_episodio(
            self.adaptar_genoma(genoma),
            max_pasos=max_pasos,
            registrar_trayectoria=registrar_trayectoria,
            seed=seed,
        )

    def accion_desde_salida(self, salida: np.ndarray) -> tuple[float, float]:
        """Convierte la salida lineal de la red en ``(steer, v_target)``.

        Aplica ``tanh`` a la primera salida para dirección en ``[-1, 1]`` y
        ``sigmoid`` estable a la segunda salida para interpolar la velocidad
        objetivo entre ``v_rev`` y ``v_max`` (v2, con reversa hasta -3 m/s)
        o entre ``v_min`` y ``v_max`` (v1 legacy).

        Args:
            salida: Arreglo 1D de longitud 2 devuelto por ``self.red.forward``.

        Returns:
            Tupla ``(steer, v_target)`` con dirección y velocidad objetivo en m/s.
        """
        z0 = float(salida[0])
        z1 = float(salida[1])
        steer = math.tanh(z0)
        if self.reversa:
            v_target = self.v_rev + sigmoid_estable(z1) * (self.v_max - self.v_rev)
        else:
            v_target = self.v_min + sigmoid_estable(z1) * (self.v_max - self.v_min)
        return steer, v_target

    def paso(self, accion: tuple[float, float]) -> None:
        """Avanza un paso de simulación ``DT`` aplicando dirección y velocidad objetivo.

        Actualiza velocidad con inercia de primer orden, limita la tasa de giro
        por adherencia lateral y baja velocidad, integra posición, contabiliza
        progreso monótono y vueltas, y evalúa estancamiento, colisión y frenada.
        Consume el tráfico de la última observación, o lo mide antes de mover
        el coche, para congelar el contador si sigue a un rival cercano en marcha.

        Args:
            accion: Tupla ``(steer, v_target)`` producida por ``accion_desde_salida``.
        """
        trafico = self._trafico_observado
        self._trafico_observado = None
        adelante, _, velocidad_adelante = trafico if trafico is not None else self._trafico()
        # Retirado (D >= 1.0): el auto no se mueve más.
        if self.retirado:
            return
        # Pits: parada en curso (no avanza) y decisión automática de entrar.
        if self.en_parada:
            self._paso_parada()
            return
        if not self.en_pits and self.decidir_pits():
            self.entrar_pits()

        steer, v_target = float(accion[0]), float(accion[1])
        v_antes = self.v

        # En el carril la red no manda: persecución pura + tope de velocidad.
        if self.en_pits:
            steer, v_target = self._accion_pits(steer, v_target)
            if self.en_parada:  # llegó al box dentro de _accion_pits
                self._paso_parada()
                return

        # Masa instantánea m = m_base + F y agarre efectivo mu_ef = mu_compuesto * f(W).
        # Por a = F/m, mayor masa aumenta la constante de tiempo efectiva tau_ef = tau * m/m_ref.
        m = self.m_base + self.combustible
        factor_masa = m / self.m_base if self.m_base > 0.0 else 1.0
        mu_ef = self.mu_efectivo()
        # Degradación por daño (D en [0, 1]): frenado, giro y v_max.
        mu_freno_ef = mu_ef * (1.0 - self.d_degrada_freno * self.dano)
        omega_max_ef = self.omega_max * (1.0 - self.d_degrada_giro * self.dano)
        v_max_ef = self.v_max_efectivo()

        # Fracción de acelerador u calculada solo desde v_target (independiente de v_antes):
        # - Con reversa=True:
        #     * v_target > 0  -> clip(v_target / v_max, 0, 1)
        #     * v_target < 0  -> clip(-v_target / |v_rev|, 0, 1) (acelerador en reversa)
        #     * v_target == 0 -> 0.0 (ralentí)
        # - Con reversa=False (modo legacy sin reversa):
        #     * clip((v_target - v_min) / (v_max - v_min), 0, 1)
        # - Si sin_combustible, u se fuerza a 0.0 más abajo.
        if self.reversa:
            if v_target > 0.0:
                u = (
                    min(1.0, max(0.0, v_target / self.v_max))
                    if self.v_max > 0.0
                    else 0.0
                )
            elif v_target < 0.0:
                abs_rev = abs(self.v_rev)
                u = (
                    min(1.0, max(0.0, -v_target / abs_rev))
                    if abs_rev > 0.0
                    else 0.0
                )
            else:
                u = 0.0
        else:
            rango = self.v_max - self.v_min
            u = (
                min(1.0, max(0.0, (v_target - self.v_min) / rango))
                if rango > 0.0
                else 0.0
            )

        # Sin combustible: marcha por inercia (u=0, v_target = v_antes) y aplica rodadura extra.
        sin_combustible = self.combustible <= 0.0
        if sin_combustible:
            u = 0.0
            v_target = v_antes

        # 1. Inercia longitudinal de primer orden escalada por masa (a = F/m).
        # Frenar es reducir |v| (o invertir el sentido): con v_antes < 0,
        # acelerar hacia atras (v_target < v_antes) NO es frenar, y frenar
        # desde reversa (v_target > v_antes, hacia 0) SI lo es. La
        # definicion ingenua `v_target < v_antes` invertia ambas: en
        # reversa se usaba tau_freno para acelerar y se omitia el tope
        # mu_ef*g*DT al frenar hacia 0.
        frenando = (v_antes > 0.0 and v_target < v_antes) or (
            v_antes < 0.0 and v_target > v_antes
        )
        tau_base = self.tau_freno if frenando else self.tau_acel
        tau_ef = tau_base * factor_masa
        self.v = v_antes + (v_target - v_antes) * (1.0 - math.exp(-self.DT / tau_ef))

        # 1b. Viento: arrastre aerodinámico sobre la velocidad relativa al
        # aire v_rel = v - W (vector). La fuerza es F = -c2 * |v_rel| * v_rel
        # (mismo término que la ecuación de combustible
        # dF/dt = -(c0*(m/m_ref) + c1*u*(m/m_ref) + c2*|v_rel|^2)). Aquí entra
        # como aceleración longitudinal a = -k_arrastre * |v_rel| * (v_rel . u)
        # sobre el rumbo u, y la componente lateral de W empuja el auto en 3.
        viento = self._viento_en_coche()
        ux, uy = math.cos(self.rumbo), math.sin(self.rumbo)
        nx, ny = -uy, ux
        v_rel_x = self.v * ux - float(viento[0])
        v_rel_y = self.v * uy - float(viento[1])
        mod_v_rel = math.hypot(v_rel_x, v_rel_y)
        v_rel_long = v_rel_x * ux + v_rel_y * uy
        self.v += -self.k_arrastre * mod_v_rel * v_rel_long * self.DT
        # Recorte siempre (no solo con viento): el piso es v_rev con
        # reversa y 0.0 sin ella, para que un viento en contra no empuje
        # el auto a velocidad negativa en modo sin reversa.
        piso_v = self.v_rev if self.reversa else 0.0
        self.v = float(np.clip(self.v, piso_v, v_max_ef))
        w_lat = float(viento[0]) * nx + float(viento[1]) * ny

        # 1c. Resistencia extra a la rodadura solo sin combustible.
        if sin_combustible and self.v != 0.0:
            dv_rod = self.k_rodadura * self.G * self.DT
            if abs(self.v) <= dv_rod:
                self.v = 0.0
            elif self.v > 0.0:
                self.v -= dv_rod
            else:
                self.v += dv_rod

        # Tope de frenada sobre la velocidad final (tras arrastre y rodadura).
        # El tope limita |dv| hacia cero en ambos sentidos: hacia adelante
        # (v_antes > 0) y desde reversa (v_antes < 0, v crece hacia 0).
        if frenando:
            max_dv_freno = mu_freno_ef * self.G * self.DT
            if v_antes > 0.0 and v_antes - self.v > max_dv_freno:
                self.v = v_antes - max_dv_freno
            elif v_antes < 0.0 and self.v - v_antes > max_dv_freno:
                self.v = v_antes + max_dv_freno

        delta_v_real = self.v - v_antes

        # 2. Límite de adherencia lateral (mu_efectivo) y atenuación a baja velocidad.
        # En reversa el giro se invierte como en un auto real (signo -1
        # cuando v < 0); la atenuación usa |v|.
        omega_lim = min(
            omega_max_ef,
            (self.a_lat_max * mu_ef) / max(abs(self.v), 1e-6),
        )
        factor_baja_vel = min(1.0, abs(self.v) / self.v_giro_ref)
        signo_giro = -1.0 if (self.reversa and self.v < 0.0) else 1.0
        theta_dot = steer * omega_lim * factor_baja_vel * signo_giro
        self.rumbo += theta_dot * self.DT

        # 2b. Consumo de combustible y desgaste de llantas del paso real.
        df_dt = (
            self.c0 * factor_masa
            + self.c1 * u * factor_masa
            + self.c2 * (mod_v_rel * mod_v_rel)
        )
        self.combustible = max(0.0, self.combustible - df_dt * self.DT)

        a_lat_real = abs(self.v * theta_dot)
        a_lon_real = abs(delta_v_real) / self.DT
        dw_dt = (
            self.k_desgaste
            * factor_masa
            * self.k_comp
            * (a_lat_real + a_lon_real)
            / self.G
        )
        self.desgaste = max(0.0, self.desgaste - dw_dt * self.DT)

        # 3. Integración cinemática de posición + empuje lateral del viento.
        self.x += self.v * math.cos(self.rumbo) * self.DT
        self.y += self.v * math.sin(self.rumbo) * self.DT
        self.x += self.factor_viento_lateral * w_lat * nx * self.DT
        self.y += self.factor_viento_lateral * w_lat * ny * self.DT
        self.posicion = (self.x, self.y)

        # Avance dentro del carril de pits (gobierna box y salida).
        if self.en_pits and not self.en_parada:
            self._pits_recorrido += max(0.0, self.v) * self.DT
            if self._pits_recorrido >= self.pit_longitud_total:
                # Salida solo cuando el auto ya volvió dentro de los muros:
                # el seguimiento lateral va con retraso y al final del
                # carril el auto aún puede estar varios metros a la
                # izquierda; sin esta guarda el chequeo de muros lo
                # marcaría chocado al instante.
                _, lateral_salida, _ = self.pista.proyectar(self.x, self.y)
                if abs(lateral_salida) <= 2.0:
                    self.en_pits = False

        self.pasos += 1

        t_actual = self.pasos * self.DT

        # 4. Registro de velocidad máxima alcanzada y primer instante al 95 %.
        self._hist_v.append(self.v)
        if self.v > self.v_max_alcanzada:
            self.v_max_alcanzada = self.v
            umbral_95 = 0.95 * self.v_max_alcanzada
            while (
                self._idx_95 < len(self._hist_v) - 1
                and self._hist_v[self._idx_95] < umbral_95
            ):
                self._idx_95 += 1
            self._t_95 = (self._idx_95 + 1) * self.DT
        else:
            if self._t_95 is None and self.v >= 0.95 * self.v_max_alcanzada:
                self._t_95 = t_actual

        self.t_v_max = self._t_95 if self.v_max_alcanzada >= 1.0 else None

        # 5. Progreso monótono y detección de cruce de meta.
        s, lateral, idx_proy = self.pista.proyectar(self.x, self.y)
        _, _, tangente = self.pista.punto_en(s)
        alineado = math.cos(self.rumbo - tangente) > 0.0
        longitud = self.pista.longitud_total
        # Solo cuenta hacia adelante: un delta <= 0 (retroceso o ruido de
        # proyección) no suma ni resta; así nadie farmea aptitud en reversa
        # (lección del exploit H1 de v0.1.0). _s_ultimo tampoco avanza en
        # reversa: al reintentar hacia adelante hay que recuperar primero
        # el terreno perdido antes de volver a sumar.
        # Ventana de meta y paso maximo relativos a la pista: la ventana
        # fija de 20 m fallaba en pistas de menos de 40 m de longitud.
        ventana_meta = min(20.0, 0.25 * longitud)
        paso_max = max(5.0, 2.0 * self.v_max * self.DT)
        if (
            alineado
            and 0.0 < s - self._s_ultimo <= paso_max
            and not (self._s_ultimo < ventana_meta and s > longitud - ventana_meta)
        ):
            self.s_total += s - self._s_ultimo
            self._s_ultimo = s
        elif (
            alineado
            and s < self._s_ultimo - 1.0
            and s < ventana_meta
            and self._s_ultimo > longitud - ventana_meta
        ):
            # Solo cuenta la vuelta si ya se avanzo mas de media pista:
            # un auto colocado detras de la linea (parrilla) la cruza a
            # los pocos metros sin haber completado ninguna vuelta.
            if self.s_total > 0.5 * longitud:
                self.vueltas += 1
            self.s_total += (longitud - self._s_ultimo) + s
            self._s_ultimo = s

        # 6. Detección de estancamiento (stall): mide avance NETO hacia
        # adelante (s_total solo crece hacia adelante). Un auto atorado
        # puede retroceder y reintentar: mientras no recupere >= 1 m hacia
        # adelante en 180 pasos (3 s) el contador sigue corriendo.
        if self.en_pits or self.en_parada:
            self._pasos_sin_avance = 0
        elif self.s_total - self.s_max < self.stall_avance_min:
            if adelante >= 10.0 or velocidad_adelante <= 0.5:
                self._pasos_sin_avance += 1
        else:
            self.s_max = self.s_total
            self._pasos_sin_avance = 0
        if self._pasos_sin_avance >= self.stall_pasos:
            self.estancado = True

        # 7. Colisión con los muros (OBB, no puntual): el morro o la zaga
        # pueden tocar el muro aunque el centro siga dentro de la pista.
        # Solo se comprueban los segmentos cercanos al índice proyectado
        # (ventana VENTANA_MUROS en cada muro). La comprobación puntual del
        # centro queda como red de seguridad (p. ej. tras una teleportación).
        # En pits no hay muros modelados en v3: ni colisión ni daño por muro.
        if not (self.en_pits or self.en_parada) and (
            abs(lateral) > self.pista.semiancho
            or obb_choca_muros(
                self.x,
                self.y,
                self.rumbo,
                self.segmentos_muro,
                self._n_segmentos_muro,
                idx_proy,
                self.VENTANA_MUROS,
            )
        ):
            # Daño por el impacto (velocidad en el momento del choque);
            # el episodio termina igualmente por chocado.
            if not self.chocado:
                self.registrar_dano(abs(self.v))
            self.chocado = True

        # 8. Detección de tiempo de frenada tras alcanzar velocidad significativa.
        if (
            self.t_v_max is not None
            and self.v_max_alcanzada >= 0.5 * self.v_max
            and self.t_frenada is None
            and self.v <= max(self.v_min, 0.25 * self.v_max_alcanzada)
        ):
            self.t_frenada = t_actual - self.t_v_max

    def obb_esquinas(self) -> np.ndarray:
        """Devuelve las 4 esquinas ``(4, 2)`` de la hitbox OBB del coche.

        Returns:
            Arreglo ``float64`` de forma ``(4, 2)`` con las esquinas en la
            posición y rumbo actuales.
        """
        return esquinas_obb(
            self.x, self.y, self.rumbo, self.LARGO_AUTO, self.ANCHO_AUTO
        )

    def colocar_en(self, s: float, lateral: float = 0.0) -> None:
        """Coloca el coche a longitud de arco ``s`` con desplazamiento lateral.

        El rumbo queda alineado con la tangente de la pista y el seguimiento
        de progreso se reinicia para que ``s_total`` se cuente desde la
        nueva posición. Lo usa ``Carrera`` para la parrilla de salida y es
        útil en pruebas (p. ej. pegar el morro al muro o enfrentar dos autos).

        Args:
            s: Longitud de arco en metros (envuelta módulo la longitud total).
            lateral: Desplazamiento lateral en metros (positivo a la izquierda
                de la dirección de avance).
        """
        x, y, tangente = self.pista.punto_en(s)
        nx, ny = -math.sin(tangente), math.cos(tangente)
        self.x = x + float(lateral) * nx
        self.y = y + float(lateral) * ny
        self.posicion = (self.x, self.y)
        self.rumbo = tangente
        self._s_ultimo = float(s) % self.pista.longitud_total
        self.s_total = 0.0
        self.s_max = 0.0
        self._pasos_sin_avance = 0

    def registrar_choque_entre_autos(self) -> None:
        """Aplica un choque entre autos: pierde la mitad de la velocidad.

        La llama ``Carrera`` cuando el OBB de este auto se solapa con el de
        otro. El factor 0.5 es la regla decidida con el OBB (2026-11-30);
        no hay corrección posicional (los autos se atraviesan). Además suma
        daño proporcional al momento transferido (``m·|Δv|``) con fuga de
        combustible (ver ``registrar_dano``).
        """
        dv = abs(self.v) * 0.5
        self.n_choques += 1
        self.v *= 0.5
        self.registrar_dano(dv)

    @property
    def coef_d(self) -> float:
        """Devuelve los puntos que se descuentan por cada choque."""
        return self.PENALIZACION_CHOQUE

    def aptitud(self) -> float:
        """Devuelve la aptitud individual por progreso, vueltas y choques.

        Los adelantamientos y la victoria se computan al evaluar el heat.
        """
        return float(
            self.coef_a * self.s_total
            + self.bonus_vuelta * self.vueltas
            - self.coef_d * self.n_choques
        )

    def terminado(self) -> bool:
        """Indica si el episodio terminó por choque, estancamiento, retiro o límite de pasos.

        Returns:
            ``True`` si el episodio concluyó, ``False`` si continúa activo.
        """
        return bool(
            self.chocado
            or self.estancado
            or self.retirado
            or self.pasos >= self.max_pasos
        )

    def telemetria(self) -> dict[str, Any]:
        """Devuelve el diccionario completo de telemetría del episodio.

        Returns:
            Diccionario con claves ``aptitud``, ``v_max``, ``t_aceleracion``,
            ``t_frenada``, ``progreso``, ``pasos``, ``vueltas``, ``chocado``,
            ``estancado``, ``n_choques``, ``viento_ms``, ``combustible``,
            ``masa``, ``desgaste``, ``mu_efectivo``, ``factor_mu_clima``,
            ``precipitacion_mm_h``, ``nieve_mm_h``, ``dano``, ``retirado``,
            ``en_pits``, ``en_parada``, ``paradas_pits`` y ``tiempo_paradas``.
        """
        t_acel = self._t_95 if self.v_max_alcanzada >= 1.0 else None
        return {
            "aptitud": self.aptitud(),
            "v_max": float(self.v_max_alcanzada),
            "t_aceleracion": float(t_acel) if t_acel is not None else None,
            "t_frenada": (
                float(self.t_frenada) if self.t_frenada is not None else None
            ),
            "progreso": float(self.s_total / self.pista.longitud_total),
            "pasos": int(self.pasos),
            "vueltas": int(self.vueltas),
            "chocado": bool(self.chocado),
            "n_choques": int(self.n_choques),
            "estancado": bool(self.estancado),
            "dano": float(self.dano),
            "retirado": bool(self.retirado),
            "en_pits": bool(self.en_pits),
            "en_parada": bool(self.en_parada),
            "paradas_pits": int(self.paradas_pits),
            "tiempo_paradas": float(self.tiempo_paradas),
            "viento_ms": float(
                np.hypot(self._viento_actual[0], self._viento_actual[1])
            ),
            "combustible": float(self.combustible),
            "masa": float(self.m_base + self.combustible),
            "desgaste": float(self.desgaste),
            "mu_efectivo": float(self.mu_efectivo()),
            "factor_mu_clima": float(self._factor_mu_clima),
            "precipitacion_mm_h": float(self.precipitacion_mm_h),
            "nieve_mm_h": float(self.nieve_mm_h),
        }

    def distancia_recorrida(self) -> float:
        """Devuelve la distancia acumulada a lo largo de la pista en metros.

        Returns:
            Valor flotante ``self.s_total``.
        """
        return float(self.s_total)
