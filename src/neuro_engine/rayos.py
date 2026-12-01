"""Intersección exacta de rayos 2D contra segmentos compilada con Numba.

Dos métodos para la distancia de un rayo a los muros de una pista:

- Intersección directa (:func:`rayos_distancia`): exacta, O(rayos ×
  segmentos de muro).
- Sphere tracing (:func:`rayos_sphere_tracing`): marcha sobre la SDF
  segura ``sdf(p) = sdf_margen - dist(p, línea central)`` (ver
  :attr:`neuro_engine.pista.Pista.sdf_margen`), con fallback a la
  intersección directa cuando se agota el cap de pasos o el origen cae
  fuera del tubo seguro. Es el método que usan ``Coches.observacion`` y
  los kernels de flota desde 2026-11-30 (decisión de Francisco: un solo
  método, sphere tracing).
"""

import math
import numpy as np
from numba import njit

_TOL_PARALELO: float = 1e-12

#: Tolerancia de parada del sphere tracing (m): cuando la SDF baja de
#: este valor se verifica el impacto contra los muros cercanos. SIN esa
#: verificación, la subestimación frente a la intersección directa sería
#: como mucho ``eps + (semiancho - sdf_margen)`` (~1.5 cm en Mónaco,
#: ~1.8 cm en la pista por defecto: solo conservadurismo del paso SDF en
#: recta, no error de distancia). CON la verificación local, la
#: discrepancia medida frente a la directa es <= 1e-9 m (máx 7.6e-13 m
#: en 262500 rayos, 24 pistas F1 + defecto; ver
#: tests/medir_252000_rayos.py).
EPS_SPHERE_TRACING: float = 0.01

#: Cap de pasos de marcha por rayo; al agotarse se cae a la intersección
#: directa exacta (con contador de fallbacks).
MAX_PASOS_SPHERE_TRACING: int = 96

# NOTA (2026-11-30, verificado): NO añadir ``fastmath=True`` a los
# núcleos de este módulo ni a los kernels de flota que integran este
# código en línea. La marcha y la verificación usan ``np.inf`` como centinela en
# reducciones de mínimo (``d_min`` y ``t_hit``) y la compilación
# standalone con fastmath las rompe: un rayo de Mónaco devolvió 35.0 m
# en vez de 33.92 m (1/2100 rayos realistas). Además fastmath se revirtió
# del árbol de trabajo el 2026-11-30 (nunca llegó a commitearse en este
# repo): rompe el determinismo bit a bit entre Magi y HAL (SHA256 de
# aptitudes distinto) y no da speedup. La versión en línea en flota se
# verificó con los kernels sin fastmath: difiere del escalar como máximo
# 3.6e-15 por rayo (último bit, por el ``prange``) y las aptitudes de
# lote difieren ≤3.2e-12 — despreciable, y el sphere tracing escalar
# difiere de la directa como máximo 7.6e-13 m (< 1e-9) en 252000 rayos
# de las 24 pistas F1 (reproducible: tests/medir_252000_rayos.py).
# Todo queda con ``@njit(cache=True)``.


@njit(cache=True)
def rayo_segmento(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Calcula la distancia desde un rayo 2D hasta su impacto con un segmento.

    Resuelve ``O + t * D = P1 + u * (P2 - P1)`` mediante productos cruzados 2D.
    Retorna ``np.inf`` cuando el rayo y el segmento son paralelos (denominador
    en valor absoluto menor que ``1e-12 * max(1.0, longitud_del_segmento)``),
    cuando ``t < 0`` o cuando ``u`` cae fuera de ``[0, 1]``.

    Args:
        ox: Coordenada X del origen del rayo.
        oy: Coordenada Y del origen del rayo.
        dx: Componente X de la dirección unitaria del rayo.
        dy: Componente Y de la dirección unitaria del rayo.
        x1: Coordenada X del primer extremo del segmento.
        y1: Coordenada Y del primer extremo del segmento.
        x2: Coordenada X del segundo extremo del segmento.
        y2: Coordenada Y del segundo extremo del segmento.

    Returns:
        Distancia ``t >= 0`` hasta el impacto, o ``np.inf`` si no intersecta.
    """
    sx = x2 - x1
    sy = y2 - y1
    denom = dx * sy - dy * sx

    seg_len = math.sqrt(sx * sx + sy * sy)
    tol = _TOL_PARALELO * (seg_len if seg_len > 1.0 else 1.0)
    if abs(denom) < tol:
        return np.inf

    rx = x1 - ox
    ry = y1 - oy

    t = (rx * sy - ry * sx) / denom
    if t < 0.0:
        return np.inf

    u = (rx * dy - ry * dx) / denom
    if u < 0.0 or u > 1.0:
        return np.inf

    return t


@njit(cache=True)
def rayos_distancia(
    ox: float,
    oy: float,
    angulos: np.ndarray,
    segmentos: np.ndarray,
    r_max: float,
) -> np.ndarray:
    """Calcula la distancia de impacto más cercana para un conjunto de rayos 2D.

    Args:
        ox: Coordenada X del origen común de los rayos.
        oy: Coordenada Y del origen común de los rayos.
        angulos: Arreglo 1D de ángulos absolutos en radianes.
        segmentos: Arreglo 2D de forma ``(n, 4)`` con columnas
            ``(x1, y1, x2, y2)``.
        r_max: Alcance máximo de detección; cualquier impacto más lejano o la
            ausencia de impacto se trunca a ``r_max``.

    Returns:
        Arreglo 1D ``float64`` con la distancia mínima para cada ángulo.
    """
    n_rayos = angulos.shape[0]
    n_segs = segmentos.shape[0]
    distancias = np.empty(n_rayos, dtype=np.float64)
    limite = float(r_max)

    for i in range(n_rayos):
        ang = angulos[i]
        dx = math.cos(ang)
        dy = math.sin(ang)
        d_min = limite

        for j in range(n_segs):
            t = rayo_segmento(
                ox,
                oy,
                dx,
                dy,
                segmentos[j, 0],
                segmentos[j, 1],
                segmentos[j, 2],
                segmentos[j, 3],
            )
            if t < d_min:
                d_min = t

        distancias[i] = d_min

    return distancias


@njit(cache=True)
def sdf_pista_jit(
    px: float,
    py: float,
    centro: np.ndarray,
    margen: float,
) -> tuple[float, int]:
    """SDF segura de la pista en ``(px, py)``: ``margen - dist(p, centro)``.

    ``margen`` es ``Pista.sdf_margen`` (``semiancho * cos(phi_max / 2)``):
    todo punto de muro está a distancia >= ``margen`` de la línea central,
    así que por la desigualdad triangular esta SDF es una cota inferior de
    la distancia real a cualquier muro (también a los del otro brazo en
    horquillas). Un valor negativo indica que el punto está fuera del tubo
    seguro (más lejos de la línea central que el muro más cercano a ella).

    Args:
        px: Coordenada X del punto.
        py: Coordenada Y del punto.
        centro: Arreglo ``(n, 2)`` con la línea central de la pista.
        margen: ``Pista.sdf_margen`` en metros.

    Returns:
        Tupla ``(sdf, idx)`` con la cota inferior (``float64``) de la
        distancia al muro más cercano (negativa fuera del tubo seguro) y
        el índice del segmento de la línea central más cercano (para la
        verificación local de :func:`rayo_sphere_tracing_jit`).
    """
    d_min = np.inf
    j_min = 0
    n = centro.shape[0]
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        x1 = centro[i, 0]
        y1 = centro[i, 1]
        x2 = centro[j, 0]
        y2 = centro[j, 1]
        vx = x2 - x1
        vy = y2 - y1
        l2 = vx * vx + vy * vy
        if l2 == 0.0:
            d = math.sqrt((px - x1) * (px - x1) + (py - y1) * (py - y1))
        else:
            t = ((px - x1) * vx + (py - y1) * vy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = px - (x1 + t * vx)
            qy = py - (y1 + t * vy)
            d = math.sqrt(qx * qx + qy * qy)
        if d < d_min:
            d_min = d
            j_min = i
    return margen - d_min, j_min


#: Semiventana (en segmentos) para la verificación local del impacto en
#: :func:`rayo_sphere_tracing_jit`: los muros cercanos al punto de parada
#: son los generados por los segmentos de la línea central en
#: ``[idx - VENTANA_VERIFICACION, idx + VENTANA_VERIFICACION]`` en cada
#: muro (``2 * (2 * VENTANA_VERIFICACION + 1)`` segmentos en total).
VENTANA_VERIFICACION: int = 3


@njit(cache=True)
def _dist_punto_segmento_jit(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Distancia de un punto a un segmento (auxiliar de la verificación).

    Args:
        px: Coordenada X del punto.
        py: Coordenada Y del punto.
        x1: Coordenada X del primer extremo del segmento.
        y1: Coordenada Y del primer extremo del segmento.
        x2: Coordenada X del segundo extremo del segmento.
        y2: Coordenada Y del segundo extremo del segmento.

    Returns:
        Distancia euclídea mínima del punto al segmento en metros
        (a un extremo si la proyección cae fuera del segmento).
    """
    vx = x2 - x1
    vy = y2 - y1
    l2 = vx * vx + vy * vy
    if l2 == 0.0:
        return math.sqrt((px - x1) * (px - x1) + (py - y1) * (py - y1))
    t = ((px - x1) * vx + (py - y1) * vy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    qx = px - (x1 + t * vx)
    qy = py - (y1 + t * vy)
    return math.sqrt(qx * qx + qy * qy)


@njit(cache=True)
def rayo_sphere_tracing_jit(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    centro: np.ndarray,
    margen: float,
    segmentos: np.ndarray,
    r_max: float,
    eps: float,
    max_pasos: int,
) -> tuple[float, int, bool]:
    """Un rayo por sphere tracing sobre la SDF de la pista.

    Marcha ``t += sdf(p)`` (el paso es una cota inferior segura de la
    distancia al muro, así que nunca cruza un muro) hasta que la SDF baja
    de ``eps`` o ``t`` alcanza ``r_max`` (truncado). Cuando la SDF baja de
    ``eps`` el punto está a menos de ``eps`` de *algún* muro, pero el rayo
    puede no impactarlo (rayo rasante que pasa junto al muro): por eso el
    impacto se VERIFICA contra los muros cercanos al punto de parada (los
    generados por los segmentos de la línea central en
    ``[idx - 3, idx + 3]`` de cada muro). Si la verificación encuentra un
    impacto, se devuelve ``t + t_impacto`` (exacto para ese muro); si no
    lo encuentra, el rayo es rasante y se avanza con el paso seguro
    ``h`` = distancia exacta al muro más cercano en la ventana. Ese
    paso rasante está acotado a ~2 cm: el muro local está a <=
    ``eps + (semiancho - margen)`` del punto de parada por construcción
    (la SDF es <= ``eps`` ahí), así que el paso no puede alcanzar otro
    brazo de la pista, que está a metros de distancia. Si el origen
    está fuera del tubo seguro (SDF negativa) o se agota ``max_pasos``
    sin converger, se cae a la intersección directa exacta contra
    ``segmentos`` y se señala con el tercer valor.

    Con la verificación, la discrepancia frente a la intersección
    directa es <= 1e-9 m (máx medido 7.6e-13 m en 262500 rayos, 24
    pistas F1 + defecto; 0 rayos con |Δ| > 1e-9). La cota
    ``eps + (semiancho - margen)`` (~1.5 cm en Mónaco) es solo la cota
    suelta SIN verificación: ``semiancho - margen`` (4.76 mm en Mónaco,
    8.22 mm en la pista por defecto) es conservadurismo del paso SDF en
    recta, no error de distancia. Los rayos que caen al fallback
    directo son exactos.

    Args:
        ox: Coordenada X del origen del rayo.
        oy: Coordenada Y del origen del rayo.
        dx: Componente X de la dirección unitaria del rayo.
        dy: Componente Y de la dirección unitaria del rayo.
        centro: Arreglo ``(n, 2)`` con la línea central de la pista.
        margen: ``Pista.sdf_margen`` en metros.
        segmentos: Arreglo ``(2 * n, 4)`` con los muros ``(x1, y1, x2, y2)``
            (izquierdo primero, derecho después; solo se usa en el
            fallback directo y en la verificación local).
        r_max: Alcance máximo; cualquier impacto más lejano o la ausencia
            de impacto se trunca a ``r_max``.
        eps: Tolerancia de parada en metros (ver
            :data:`EPS_SPHERE_TRACING`).
        max_pasos: Cap de pasos de marcha (ver
            :data:`MAX_PASOS_SPHERE_TRACING`).

    Returns:
        Tupla ``(t, n_pasos, cayo_fallback)`` con la distancia de impacto
        (truncada a ``r_max``), los pasos de marcha usados (en fallback,
        los realmente marchados antes de caer a la directa; 0 si el
        origen está fuera del tubo seguro) y si se usó el fallback
        directo.
    """
    limite = float(r_max)
    n_centro = centro.shape[0]
    t = 0.0
    n_marchados = 0
    for k in range(int(max_pasos)):
        px = ox + t * dx
        py = oy + t * dy
        d, idx = sdf_pista_jit(px, py, centro, margen)
        if d < 0.0:
            break
        if d <= eps:
            # Verificación local: impacto contra los muros cercanos y
            # distancia exacta al muro más cercano en la ventana.
            t_hit = np.inf
            h_win = np.inf
            for lado in range(2):
                base = lado * n_centro
                for off in range(-VENTANA_VERIFICACION, VENTANA_VERIFICACION + 1):
                    j = idx + off
                    j = j % n_centro
                    s = segmentos[base + j, 0]
                    s1 = segmentos[base + j, 1]
                    s2 = segmentos[base + j, 2]
                    s3 = segmentos[base + j, 3]
                    tt = rayo_segmento(px, py, dx, dy, s, s1, s2, s3)
                    if tt < t_hit:
                        t_hit = tt
                    h = _dist_punto_segmento_jit(px, py, s, s1, s2, s3)
                    if h < h_win:
                        h_win = h
            if t_hit < np.inf:
                if t + t_hit >= limite:
                    return limite, k + 1, False
                return t + t_hit, k + 1, False
            # Rasante: el rayo no impacta el muro cercano; paso seguro
            # igual a la distancia exacta al muro más cercano en la
            # ventana. El paso está acotado a ~2 cm (``eps`` +
            # ``semiancho - margen``: el muro local está ahí por
            # construcción), así que no puede cruzar hasta otro brazo;
            # si la ventana no contuviera el primer impacto, el peor
            # caso es devolver un impacto posterior o agotar el cap e
            # ir al fallback exacto, nunca un bucle.
            paso = h_win if h_win > d else d
            t += paso
            n_marchados += 1
            if t >= limite:
                return limite, k + 1, False
            continue
        t += d
        n_marchados += 1
        if t >= limite:
            return limite, k + 1, False
    # Fallback: intersección directa exacta (origen fuera del tubo seguro
    # o cap de pasos agotado en un rayo rasante).
    d_min = limite
    for j in range(segmentos.shape[0]):
        tt = rayo_segmento(
            ox,
            oy,
            dx,
            dy,
            segmentos[j, 0],
            segmentos[j, 1],
            segmentos[j, 2],
            segmentos[j, 3],
        )
        if tt < d_min:
            d_min = tt
    # Pasos REALES marchados (m1): si el origen estaba fuera del tubo
    # el bucle se rompió sin marchar (0); si se agotó el cap, cada
    # iteración marchó una vez (``max_pasos``). Antes se devolvía
    # siempre ``max_pasos`` (96) también en los fallbacks inmediatos.
    return d_min, n_marchados, True


@njit(cache=True)
def rayos_sphere_tracing_jit(
    ox: float,
    oy: float,
    angulos: np.ndarray,
    centro: np.ndarray,
    margen: float,
    segmentos: np.ndarray,
    r_max: float,
    eps: float,
    max_pasos: int,
    distancias: np.ndarray,
    pasos_out: np.ndarray,
    fallbacks_out: np.ndarray,
) -> None:
    """Lote de rayos por sphere tracing (un origen común).

    Equivale a llamar :func:`rayo_sphere_tracing_jit` una vez por ángulo.

    Args:
        ox: Coordenada X del origen común de los rayos.
        oy: Coordenada Y del origen común de los rayos.
        angulos: Arreglo 1D de ángulos absolutos en radianes.
        centro: Arreglo ``(n, 2)`` con la línea central de la pista.
        margen: ``Pista.sdf_margen`` en metros.
        segmentos: Arreglo ``(m, 4)`` con los muros ``(x1, y1, x2, y2)``.
        r_max: Alcance máximo de detección; los impactos más lejanos
            o ausentes se truncan a ``r_max``.
        eps: Tolerancia de parada en metros.
        max_pasos: Cap de pasos de marcha por rayo.
        distancias: Salida ``(n_rayos,)`` con la distancia de impacto
            por ángulo, truncada a ``r_max``.
        pasos_out: Salida ``(n_rayos,)`` int64 con los pasos de marcha
            de cada rayo.
        fallbacks_out: Salida ``(n_rayos,)`` int64 con el fallback (0/1)
            a intersección directa de cada rayo.

    Returns:
        Nada; los resultados se escriben en ``distancias``,
        ``pasos_out`` y ``fallbacks_out``.
    """
    n_rayos = angulos.shape[0]
    for i in range(n_rayos):
        ang = angulos[i]
        t, n_pasos, fb = rayo_sphere_tracing_jit(
            ox,
            oy,
            math.cos(ang),
            math.sin(ang),
            centro,
            margen,
            segmentos,
            r_max,
            eps,
            max_pasos,
        )
        distancias[i] = t
        pasos_out[i] = n_pasos
        fallbacks_out[i] = 1 if fb else 0


def rayos_sphere_tracing(
    ox: float,
    oy: float,
    angulos: np.ndarray,
    centro: np.ndarray,
    margen: float,
    segmentos: np.ndarray,
    r_max: float,
    eps: float = EPS_SPHERE_TRACING,
    max_pasos: int = MAX_PASOS_SPHERE_TRACING,
    stats: dict | None = None,
) -> np.ndarray:
    """Distancias de impacto por sphere tracing para un conjunto de rayos.

    Envoltorio Python de :func:`rayos_sphere_tracing_jit`. Frente a la
    intersección directa (:func:`rayos_distancia`) la discrepancia es
    <= 1e-9 m (máx medido 7.6e-13 m en 262500 rayos); la cota
    ``eps + (semiancho - margen)`` (~1.5 cm en Mónaco) es solo la cota
    suelta sin verificación local (conservadurismo del paso SDF en
    recta, no error de distancia). Los rayos que caen al fallback
    directo son exactos.

    Args:
        ox: Coordenada X del origen común de los rayos.
        oy: Coordenada Y del origen común de los rayos.
        angulos: Arreglo 1D de ángulos absolutos en radianes.
        centro: Arreglo ``(n, 2)`` con la línea central de la pista.
        margen: ``Pista.sdf_margen`` en metros.
        segmentos: Arreglo ``(m, 4)`` con los muros ``(x1, y1, x2, y2)``.
        r_max: Alcance máximo de detección.
        eps: Tolerancia de parada en metros.
        max_pasos: Cap de pasos de marcha por rayo.
        stats: Si se pasa un dict, se rellena con ``pasos`` (pasos de
            marcha totales), ``fallbacks`` (rayos con fallback directo) y
            ``rayos`` (número de rayos).

    Returns:
        Arreglo 1D ``float64`` con la distancia de impacto por ángulo,
        truncada a ``r_max``.
    """
    ang = np.ascontiguousarray(angulos, dtype=np.float64)
    cen = np.ascontiguousarray(centro, dtype=np.float64)
    seg = np.ascontiguousarray(segmentos, dtype=np.float64)
    distancias = np.empty(ang.shape[0], dtype=np.float64)
    pasos = np.empty(ang.shape[0], dtype=np.int64)
    fallbacks = np.empty(ang.shape[0], dtype=np.int64)
    rayos_sphere_tracing_jit(
        float(ox),
        float(oy),
        ang,
        cen,
        float(margen),
        seg,
        float(r_max),
        float(eps),
        int(max_pasos),
        distancias,
        pasos,
        fallbacks,
    )
    if stats is not None:
        stats["pasos"] = int(pasos.sum())
        stats["fallbacks"] = int(fallbacks.sum())
        stats["rayos"] = int(ang.shape[0])
    return distancias


def segmentos_desde_polilinea(
    puntos: np.ndarray,
    cerrado: bool = True,
) -> np.ndarray:
    """Convierte una polilínea 2D en un arreglo de segmentos consecutivos.

    Args:
        puntos: Arreglo 2D de forma ``(n, 2)`` con las coordenadas ``(x, y)``
            de los vértices en orden.
        cerrado: Si es ``True``, añade el segmento que une el último vértice
            con el primero.

    Returns:
        Arreglo 2D ``float64`` contiguo de forma ``(m, 4)`` con columnas
        ``(x1, y1, x2, y2)``.

    Raises:
        ValueError: Si ``puntos`` no tiene forma ``(n, 2)``.
    """
    pts = np.asarray(puntos, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(
            f"Se esperaba un arreglo de forma (n, 2), se recibió {pts.shape}."
        )

    n = pts.shape[0]
    if n < 2:
        return np.empty((0, 4), dtype=np.float64)

    if cerrado:
        p1 = pts
        p2 = np.roll(pts, -1, axis=0)
    else:
        p1 = pts[:-1]
        p2 = pts[1:]

    return np.ascontiguousarray(np.hstack((p1, p2)), dtype=np.float64)
