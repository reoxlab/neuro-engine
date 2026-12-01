"""Colisiones con hitbox rectángulo orientado (OBB) para neuro-autos.

Decisión de Francisco (2026-11-30 00:38): el auto es largo y angosto y la
figura de colisión debe seguir su forma — rectángulo orientado (OBB), NO
círculos. Un círculo que contuviera el morro (radio ~2.8 m) sería casi tan
ancho como media pista en las curvas y chocaría con muros que el auto real
no toca; un círculo inscrito en el ancho (radio 1 m) dejaría el morro y la
zaga fuera de la hitbox.

Dimensiones (``LARGO_AUTO`` x ``ANCHO_AUTO``):
    5.6 m x 2.0 m, proporciones de un F1 real (largo ~5.63 m; ancho máximo
    reglamentario 2.0 m). Coinciden con el sprite de ``demo/vista.py``
    (5.6 m de largo; 2.2 m con ruedas, el cuerpo 2.0 m), así que hitbox y
    dibujo concuerdan.

Método: ejes de separación (SAT).
    - OBB vs OBB: 4 ejes (los 2 de cada rectángulo).
    - OBB vs segmento: 3 ejes (los 2 del OBB + la perpendicular del segmento).
    El contacto tangente cuenta como choque (tolerancia 1e-9 m).

Rendimiento: el SAT está en Numba (``@njit``) y el chequeo de muros solo
recorre una ventana de segmentos alrededor del índice proyectado del auto,
así que el coste por paso es de unas decenas de proyecciones.
"""

import math

import numpy as np
from numba import njit

# Dimensiones de la hitbox del auto en metros (ver docstring del módulo).
LARGO_AUTO: float = 5.6
ANCHO_AUTO: float = 2.0

# Tolerancia de contacto: por debajo de ella dos figuras que se tocan
# exactamente se consideran en contacto (choque), no separadas.
_TOL_CONTACTO: float = 1e-9


def esquinas_obb(
    cx: float,
    cy: float,
    rumbo: float,
    largo: float = LARGO_AUTO,
    ancho: float = ANCHO_AUTO,
) -> np.ndarray:
    """Devuelve las 4 esquinas del OBB como arreglo ``(4, 2)``.

    Orden: morro-izquierda, morro-derecha, zaga-derecha, zaga-izquierda
    (recorrido en sentido horario visto con ``+Y`` hacia arriba).

    Args:
        cx: Coordenada X del centro del rectángulo.
        cy: Coordenada Y del centro del rectángulo.
        rumbo: Ángulo del eje longitudinal (morro) en radianes.
        largo: Longitud del rectángulo en metros.
        ancho: Anchura del rectángulo en metros.

    Returns:
        Arreglo ``float64`` de forma ``(4, 2)`` con las esquinas.
    """
    hl = 0.5 * float(largo)
    hw = 0.5 * float(ancho)
    cu = math.cos(float(rumbo))
    su = math.sin(float(rumbo))
    # u = eje longitudinal (morro), w = eje lateral izquierdo (-sin, cos).
    esquinas = np.empty((4, 2), dtype=np.float64)
    for k, (a, b) in enumerate(((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))):
        esquinas[k, 0] = cx + a * cu - b * su
        esquinas[k, 1] = cy + a * su + b * cu
    return esquinas


@njit(cache=True)
def obb_vs_segmento_jit(
    cx: float,
    cy: float,
    cos_r: float,
    sin_r: float,
    hl: float,
    hw: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> bool:
    """SAT entre un OBB y un segmento (ejes del OBB + perpendicular del segmento).

    Un segmento degenerado (longitud ~0) se trata como un punto.
    """
    sx = x2 - x1
    sy = y2 - y1
    seg_len = math.sqrt(sx * sx + sy * sy)

    # Ejes: u (longitudinal del OBB), w (lateral del OBB), n (perp. al segmento).
    if seg_len < 1e-12:
        # Segmento degenerado: punto dentro del OBB si sus proyecciones
        # sobre u y w caen dentro de los semiejes.
        rx = x1 - cx
        ry = y1 - cy
        pu = rx * cos_r + ry * sin_r
        pw = -rx * sin_r + ry * cos_r
        return abs(pu) <= hl + _TOL_CONTACTO and abs(pw) <= hw + _TOL_CONTACTO

    nx = -sy / seg_len
    ny = sx / seg_len

    # Eje u: proyección del centro y radio del OBB; intervalo del segmento.
    c = cx * cos_r + cy * sin_r
    r = hl  # |u . u| = 1, |w . u| = 0
    p1 = x1 * cos_r + y1 * sin_r
    p2 = x2 * cos_r + y2 * sin_r
    if p1 > p2:
        p1, p2 = p2, p1
    if p2 < c - r - _TOL_CONTACTO or p1 > c + r + _TOL_CONTACTO:
        return False

    # Eje w.
    c = -cx * sin_r + cy * cos_r
    r = hw
    p1 = -x1 * sin_r + y1 * cos_r
    p2 = -x2 * sin_r + y2 * cos_r
    if p1 > p2:
        p1, p2 = p2, p1
    if p2 < c - r - _TOL_CONTACTO or p1 > c + r + _TOL_CONTACTO:
        return False

    # Eje n (perpendicular al segmento): el OBB proyecta un radio
    # hl*|u.n| + hw*|w.n| y el segmento proyecta un único valor.
    un = cos_r * nx + sin_r * ny
    wn = -sin_r * nx + cos_r * ny
    c = cx * nx + cy * ny
    r = hl * abs(un) + hw * abs(wn)
    p = x1 * nx + y1 * ny
    if p < c - r - _TOL_CONTACTO or p > c + r + _TOL_CONTACTO:
        return False

    return True


@njit(cache=True)
def obb_vs_obb_jit(
    cx1: float,
    cy1: float,
    cos1: float,
    sin1: float,
    hl1: float,
    hw1: float,
    cx2: float,
    cy2: float,
    cos2: float,
    sin2: float,
    hl2: float,
    hw2: float,
) -> bool:
    """SAT entre dos OBB (los 4 ejes: 2 por rectángulo)."""
    # Eje u1.
    c1 = cx1 * cos1 + cy1 * sin1
    c2 = cx2 * cos1 + cy2 * sin1
    r1 = hl1
    r2 = hl2 * abs(cos2 * cos1 + sin2 * sin1) + hw2 * abs(-sin2 * cos1 + cos2 * sin1)
    if abs(c1 - c2) > r1 + r2 + _TOL_CONTACTO:
        return False

    # Eje w1.
    c1 = -cx1 * sin1 + cy1 * cos1
    c2 = -cx2 * sin1 + cy2 * cos1
    r1 = hw1
    r2 = hl2 * abs(cos2 * (-sin1) + sin2 * cos1) + hw2 * abs(-sin2 * (-sin1) + cos2 * cos1)
    if abs(c1 - c2) > r1 + r2 + _TOL_CONTACTO:
        return False

    # Eje u2.
    c1 = cx1 * cos2 + cy1 * sin2
    c2 = cx2 * cos2 + cy2 * sin2
    r1 = hl1 * abs(cos1 * cos2 + sin1 * sin2) + hw1 * abs(-sin1 * cos2 + cos1 * sin2)
    r2 = hl2
    if abs(c1 - c2) > r1 + r2 + _TOL_CONTACTO:
        return False

    # Eje w2.
    c1 = -cx1 * sin2 + cy1 * cos2
    c2 = -cx2 * sin2 + cy2 * cos2
    r1 = hl1 * abs(cos1 * (-sin2) + sin1 * cos2) + hw1 * abs(-sin1 * (-sin2) + cos1 * cos2)
    r2 = hw2
    if abs(c1 - c2) > r1 + r2 + _TOL_CONTACTO:
        return False

    return True


@njit(cache=True)
def obb_choca_muros_jit(
    cx: float,
    cy: float,
    cos_r: float,
    sin_r: float,
    hl: float,
    hw: float,
    segmentos: np.ndarray,
    n: int,
    idx: int,
    ventana: int,
) -> bool:
    """Indica si el OBB toca algún segmento de muro cercano al índice ``idx``.

    ``segmentos`` es el arreglo ``(2*n, 4)`` de ``Pista.muros()`` (primero el
    muro izquierdo, luego el derecho); se comprueban los segmentos
    ``idx - ventana .. idx + ventana`` (módulo ``n``) de cada muro. Se exige
    ``ventana < n`` (lo garantiza el envoltorio Python).
    """
    for k in range(-ventana, ventana + 1):
        j = idx + k
        if j < 0:
            j += n
        elif j >= n:
            j -= n
        # Muro izquierdo (fila j) y muro derecho (fila n + j).
        if obb_vs_segmento_jit(
            cx, cy, cos_r, sin_r, hl, hw,
            segmentos[j, 0], segmentos[j, 1], segmentos[j, 2], segmentos[j, 3],
        ):
            return True
        if obb_vs_segmento_jit(
            cx, cy, cos_r, sin_r, hl, hw,
            segmentos[n + j, 0], segmentos[n + j, 1],
            segmentos[n + j, 2], segmentos[n + j, 3],
        ):
            return True
    return False


def obb_vs_segmento(
    cx: float,
    cy: float,
    rumbo: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    largo: float = LARGO_AUTO,
    ancho: float = ANCHO_AUTO,
) -> bool:
    """Envoltorio Python de :func:`obb_vs_segmento_jit`."""
    return bool(
        obb_vs_segmento_jit(
            float(cx), float(cy),
            math.cos(float(rumbo)), math.sin(float(rumbo)),
            0.5 * float(largo), 0.5 * float(ancho),
            float(x1), float(y1), float(x2), float(y2),
        )
    )


def obb_vs_obb(
    cx1: float,
    cy1: float,
    rumbo1: float,
    cx2: float,
    cy2: float,
    rumbo2: float,
    largo1: float = LARGO_AUTO,
    ancho1: float = ANCHO_AUTO,
    largo2: float = LARGO_AUTO,
    ancho2: float = ANCHO_AUTO,
) -> bool:
    """Envoltorio Python de :func:`obb_vs_obb_jit`."""
    return bool(
        obb_vs_obb_jit(
            float(cx1), float(cy1),
            math.cos(float(rumbo1)), math.sin(float(rumbo1)),
            0.5 * float(largo1), 0.5 * float(ancho1),
            float(cx2), float(cy2),
            math.cos(float(rumbo2)), math.sin(float(rumbo2)),
            0.5 * float(largo2), 0.5 * float(ancho2),
        )
    )


def obb_choca_muros(
    cx: float,
    cy: float,
    rumbo: float,
    segmentos: np.ndarray,
    n_segmentos: int,
    idx: int,
    ventana: int = 10,
    largo: float = LARGO_AUTO,
    ancho: float = ANCHO_AUTO,
) -> bool:
    """Indica si el OBB centrado en ``(cx, cy)`` con ``rumbo`` toca algún muro.

    Args:
        cx: Coordenada X del centro del auto.
        cy: Coordenada Y del centro del auto.
        rumbo: Ángulo del eje longitudinal (morro) en radianes.
        segmentos: Arreglo ``(2*n, 4)`` de ``Pista.muros()``.
        n_segmentos: Número de segmentos por muro (``n``; ``2*n`` filas).
        idx: Índice del segmento de línea central más cercano al auto
            (el que devuelve ``Pista.proyectar``).
        ventana: Segmentos comprobados a cada lado de ``idx`` en cada muro.
        largo: Longitud de la hitbox en metros.
        ancho: Anchura de la hitbox en metros.

    Returns:
        ``True`` si el OBB toca algún segmento de muro de la ventana.
    """
    n = int(n_segmentos)
    ventana_ef = max(0, min(int(ventana), n - 1))
    return bool(
        obb_choca_muros_jit(
            float(cx), float(cy),
            math.cos(float(rumbo)), math.sin(float(rumbo)),
            0.5 * float(largo), 0.5 * float(ancho),
            np.ascontiguousarray(segmentos, dtype=np.float64),
            n, int(idx), ventana_ef,
        )
    )
