"""Pistas de F1 del grupo A (calendario 2026) para neuro-engine.

Aproximaciones a escala 0.17816 (la misma que pista_monaco, ~1:5,6),
construidas con arcos circulares y rectas (_arco, _recta,
_anexar_tramo_arco de .pista), continuidad de tangente C1 en todos
los empalmes, recorrido en sentido horario (+Y arriba), cierre exacto
resolviendo un sistema 2x2 para dos rectas de longitud libre y salida
en (0, 0). Son APROXIMACIONES, no trazo GPS: las separaciones entre
tramos se exageran donde el trazado real, a esta escala, quedaria mas
estrecho que el propio ancho de la pista (10 m con el semiancho por
defecto), como hizo pista_monaco.

Dos decisiones de diseno que conviene conocer:

1. Cap de barrido por pista ("cap" en el diseno). Los barridos reales
   de varias curvas superan los 100 grados (horquillas de 150-185
   grados); a esta escala esos giros pliegan el trazado sobre si
   mismo (autointersecciones y piernas a menos de 12 m). El cap limita
   el barrido maximo y el giro restante se reparte entre las demas
   curvas, de modo que la suma sigue siendo exactamente -360 grados.
   La secuencia de direcciones (izquierda/derecha) y el numero de
   curvas se conservan; la magnitud de cada giro es aproximada.
   Caps: Australia sin cap (max 110 grados), Yeda 160, Canada 140,
   Suzuka 110, Miami 90, Barein 80, Shanghai 70, Barcelona 70.
2. Yeda y Miami son ANTIHORARIAS en la realidad y aqui van ESPEJADAS
   (izquierda <-> derecha) para mantener el sentido horario de la
   convencion. Suzuka es un 8 en la realidad (giro neto ~0 grados):
   aqui se aproxima como un lazo simple, con el lobulo este como
   vuelta casi completa y el oeste (Hairpin, Spoon, 130R, Casio
   Triangle) como protuberancia; el cruce del 8 no se reproduce.

Cada funcion devuelve una Pista con el atributo ``curvas_<clave>``
y el atributo ``cierre_m``: error de cierre de la polilinea en metros
(< 1e-6 m por construccion). La escala comun es ``ESCALA = 0.17816``:
longitud_sim = longitud_real_m * ESCALA.

Cada funcion devuelve una Pista con el atributo ``curvas_<clave>``:
tupla de (nombre, s) con el nombre de cada curva y su posicion de
inicio en longitud de arco s (metros), en orden de recorrido, con la
misma contabilidad de indices que curvas_monaco. El numero de hitos
es el numero de curvas declarado del circuito.

``REGISTRO_PISTAS`` reune los metadatos de cada pista, incluido
``"vueltas"`` (formato real F1, ~305 km). El formato corto de 10
vueltas para videos es la constante global ``VUELTAS_CORTO``.
"""

import math

import numpy as np

from .pista import Pista, _anexar_tramo_arco, _recta


VUELTAS_CORTO = 10

ESCALA: float = 0.17816
"""Escala comun del lote: longitud_sim = longitud_real_m * ESCALA."""

_TOL_CIERRE = 1e-6


def _n_arco(barrido_deg: float) -> int:
    """Muestras de un arco: ~1 punto cada 5 grados (como Mónaco)."""
    return max(3, int(abs(barrido_deg) / 5.0) + 1)


def _n_recta(longitud: float) -> int:
    """Muestras de una recta: ~1 punto cada 4 m (como Mónaco)."""
    return max(3, int(longitud / 4.0) + 1)


def _construir_desde_tabla(tramos_def, libres, rumbo0, semiancho=5.0):
    """Constructor generico estilo pista_monaco (dos fases).

    tramos_def: lista de (nombre, kind, radio|None, barrido|None,
    longitud|None, n|None). kind "recta": longitud en m (None = libre,
    resuelta por el cierre 2x2); kind "arco": barrido en grados
    (negativo = derecha) y radio en metros.
    Devuelve (pista, resueltos, det, tramos, residuo_cierre).
    """
    x, y, rumbo = 0.0, 0.0, rumbo0
    rumbos_libres: dict[str, float] = {}
    for nombre, kind, radio, barrido, longitud, _n in tramos_def:
        if kind == "recta":
            if nombre in libres:
                rumbos_libres[nombre] = rumbo
            else:
                assert longitud is not None
                x += longitud * math.cos(rumbo)
                y += longitud * math.sin(rumbo)
        else:
            assert radio is not None and barrido is not None
            _, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, radio, barrido, 2)
    matriz = np.array(
        [
            [math.cos(rumbos_libres[libres[0]]), math.cos(rumbos_libres[libres[1]])],
            [math.sin(rumbos_libres[libres[0]]), math.sin(rumbos_libres[libres[1]])],
        ],
        dtype=np.float64,
    )
    det = float(np.linalg.det(matriz))
    if abs(det) < 0.2:
        raise ValueError(f"cierre casi singular det={det:.3g}")
    sol = np.linalg.solve(matriz, np.array([-x, -y], dtype=np.float64))
    resueltos = {libres[0]: float(sol[0]), libres[1]: float(sol[1])}
    for nombre, valor in resueltos.items():
        if valor <= 0.0:
            raise ValueError(f"cierre no positivo {nombre}: {valor:.3f} m")

    tramos: list[np.ndarray] = []
    x, y, rumbo = 0.0, 0.0, rumbo0
    for nombre, kind, radio, barrido, longitud, n in tramos_def:
        if kind == "recta":
            if nombre in libres:
                longitud = resueltos[nombre]
                n_m = _n_recta(longitud)
            else:
                assert longitud is not None and n is not None
                n_m = n
            x_fin = x + float(longitud) * math.cos(rumbo)
            y_fin = y + float(longitud) * math.sin(rumbo)
            tramos.append(_recta((x, y), (x_fin, y_fin), n_m))
            x, y = x_fin, y_fin
        else:
            assert radio is not None and barrido is not None and n is not None
            pts, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, radio, barrido, n)
            tramos.append(pts)
    polilinea = np.vstack(tramos)
    residuo = math.hypot(
        float(polilinea[-1, 0] - polilinea[0, 0]),
        float(polilinea[-1, 1] - polilinea[0, 1]),
    )
    if residuo > _TOL_CIERRE:
        polilinea = np.vstack((polilinea, polilinea[0:1]))
    pista = Pista(polilinea, semiancho=semiancho)
    pista.cierre_m = residuo  # type: ignore[attr-defined]
    return pista, resueltos, det, tramos, residuo


def _hitos(pista, tramos_def, tramos, nombres_hito):
    """Hitos (nombre, s) con la contabilidad de indices de Mónaco.

    La s de inicio de cada tramo nombrado, leida del acumulado real de
    la polilinea limpia. El vertice de inicio del tramo k es el ultimo
    vertice mantenido antes de ese tramo (cada tramo comparte su primer
    punto con el final del anterior).
    """
    indice_por_tramo: dict[str, int] = {}
    mantenidos = 0
    for k, (nombre, _kind, _r, _b, _l, _n) in enumerate(tramos_def):
        if k == 0:
            indice_por_tramo[nombre] = 0
        else:
            indice_por_tramo[nombre] = mantenidos - 1
        mantenidos += len(tramos[k]) - (1 if k > 0 else 0)
    hitos: list[tuple[str, float]] = []
    for nombre_hito in nombres_hito:
        idx = indice_por_tramo[nombre_hito]
        hitos.append((nombre_hito, float(pista.acumulado[idx])))
    return tuple(hitos)


def pista_australia(semiancho: float = 5.0) -> Pista:
    """Albert Park (Australia): 5278 m reales,
    14 curvas, 58 vueltas.

    Aproximación a escala 0.17816 (940.22 m en sim,
    340 vértices, radio mínimo 12 m,
    separación entre piernas 24.39 m). Las dos
    rectas libres del cierre 2x2 son 'Recta principal' (81.01 m)
    y 'Recta del lago' (99.61 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, None, None),
        ("Jones", "arco", 16.0, -69.5, None, 14),
        ("Recta T1-T2", "recta", None, None, 16.95, 5),
        ("Brabham", "arco", 25.0, 68.0, None, 14),
        ("Recta T2-T3", "recta", None, None, 70.75, 18),
        ("Curva 3", "arco", 12.0, -112.4, None, 23),
        ("Recta T3-T4", "recta", None, None, 18.50, 5),
        ("Curva 4", "arco", 16.0, 80.0, None, 17),
        ("Recta T4-T5", "recta", None, None, 27.93, 7),
        ("Whiteford", "arco", 28.0, -57.2, None, 12),
        ("Recta T5-T6", "recta", None, None, 13.97, 4),
        ("Curva 6", "arco", 22.0, -82.8, None, 17),
        ("Recta T6-T7", "recta", None, None, 13.06, 4),
        ("Marina", "arco", 35.0, 39.0, None, 8),
        ("Recta T7-T8", "recta", None, None, 24.29, 7),
        ("Lauda", "arco", 25.0, -69.5, None, 14),
        ("Recta del lago", "recta", None, None, None, None),
        ("Curva 9", "arco", 30.0, 44.0, None, 9),
        ("Recta T9-T10", "recta", None, None, 18.66, 5),
        ("Curva 10", "arco", 30.0, -45.0, None, 10),
        ("Recta T10-T11", "recta", None, None, 88.09, 23),
        ("Ascari", "arco", 13.0, -80.7, None, 17),
        ("Recta T11-T12", "recta", None, None, 54.35, 14),
        ("Stewart", "arco", 18.0, -84.8, None, 17),
        ("Recta T12-T13", "recta", None, None, 34.93, 9),
        ("Senna", "arco", 12.0, 107.0, None, 22),
        ("Recta T13-T14", "recta", None, None, 25.23, 7),
        ("Prost", "arco", 18.0, -96.1, None, 20),
    ]
    libres = ['Recta principal', 'Recta del lago']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_australia = _hitos(pista, tramos_def, _tramos, [
        "Jones",
        "Brabham",
        "Curva 3",
        "Curva 4",
        "Whiteford",
        "Curva 6",
        "Marina",
        "Lauda",
        "Curva 9",
        "Curva 10",
        "Ascari",
        "Stewart",
        "Senna",
        "Prost",
    ])
    return pista


def pista_china(semiancho: float = 5.0) -> Pista:
    """Shanghái (China): 5451 m reales,
    16 curvas, 56 vueltas.

    Aproximación a escala 0.17816 (971.06 m en sim,
    419 vértices, radio mínimo 11 m,
    separación entre piernas 21.33 m). Las dos
    rectas libres del cierre 2x2 son 'Recta principal' (126.49 m)
    y 'Recta trasera' (196.94 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, None, None),
        ("Caracol (T1)", "arco", 12.0, -109.6, None, 22),
        ("Recta T1-T2", "recta", None, None, 24.71, 7),
        ("Caracol (T2)", "arco", 11.0, -109.3, None, 22),
        ("Recta T2-T3", "recta", None, None, 15.41, 4),
        ("Horquilla (T3)", "arco", 11.0, 70.0, None, 15),
        ("Recta T3-T4", "recta", None, None, 14.31, 4),
        ("Curva 4", "arco", 12.0, 70.0, None, 15),
        ("Recta T4-T5", "recta", None, None, 48.63, 13),
        ("Kink (T5)", "arco", 30.0, -35.9, None, 8),
        ("Recta T5-T6", "recta", None, None, 24.10, 7),
        ("Horquilla (T6)", "arco", 11.0, -109.3, None, 22),
        ("Recta T6-T7", "recta", None, None, 35.72, 9),
        ("Curva 7", "arco", 14.0, 70.0, None, 15),
        ("Recta T7-T8", "recta", None, None, 14.63, 4),
        ("Curva 8", "arco", 13.0, -109.3, None, 22),
        ("Recta T8-T9", "recta", None, None, 32.95, 9),
        ("Curva 9", "arco", 11.0, 70.0, None, 15),
        ("Recta T9-T10", "recta", None, None, 14.66, 4),
        ("Curva 10", "arco", 13.0, 68.0, None, 14),
        ("Recta T10-T11", "recta", None, None, 13.36, 4),
        ("Curva 11", "arco", 11.0, 70.0, None, 15),
        ("Recta T11-T12", "recta", None, None, 17.14, 5),
        ("Curva 12", "arco", 11.0, -109.3, None, 22),
        ("Recta T12-T13", "recta", None, None, 14.28, 4),
        ("Curva 13 (larga)", "arco", 12.0, -109.3, None, 22),
        ("Recta trasera", "recta", None, None, None, None),
        ("Horquilla (T14)", "arco", 11.0, -109.3, None, 22),
        ("Recta T14-T15", "recta", None, None, 18.25, 5),
        ("Curva 15", "arco", 30.0, -43.7, None, 9),
        ("Recta T15-T16", "recta", None, None, 60.61, 16),
        ("Curva 16", "arco", 13.0, 67.0, None, 14),
    ]
    libres = ['Recta principal', 'Recta trasera']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_china = _hitos(pista, tramos_def, _tramos, [
        "Caracol (T1)",
        "Caracol (T2)",
        "Horquilla (T3)",
        "Curva 4",
        "Kink (T5)",
        "Horquilla (T6)",
        "Curva 7",
        "Curva 8",
        "Curva 9",
        "Curva 10",
        "Curva 11",
        "Curva 12",
        "Curva 13 (larga)",
        "Horquilla (T14)",
        "Curva 15",
        "Curva 16",
    ])
    return pista


def pista_japon(semiancho: float = 5.0) -> Pista:
    """Suzuka (Japón): 5807 m reales,
    18 curvas, 53 vueltas.

    Aproximación a escala 0.17816 (1034.46 m en sim,
    443 vértices, radio mínimo 11 m,
    separación entre piernas 23.89 m). Las dos
    rectas libres del cierre 2x2 son 'Recta principal' (281.90 m)
    y 'Recta T7-T8' (192.99 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, None, None),
        ("First Curve (T1)", "arco", 15.0, -66.3, None, 14),
        ("Recta T1-T2", "recta", None, None, 71.26, 18),
        ("First Curve (T2)", "arco", 12.0, -115.8, None, 24),
        ("Recta T2-T3", "recta", None, None, 6.68, 3),
        ("S Curves (T3)", "arco", 18.0, 53.0, None, 11),
        ("Recta T3-T4", "recta", None, None, 29.57, 8),
        ("S Curves (T4)", "arco", 15.0, -87.4, None, 18),
        ("Recta T4-T5", "recta", None, None, 3.00, 3),
        ("S Curves (T5)", "arco", 18.0, 70.0, None, 15),
        ("Recta T5-T6", "recta", None, None, 17.21, 5),
        ("S Curves (T6)", "arco", 12.0, -115.8, None, 24),
        ("Recta T6-T7", "recta", None, None, 10.69, 3),
        ("Dunlop (T7)", "arco", 15.0, 110.0, None, 23),
        ("Recta T7-T8", "recta", None, None, None, None),
        ("Degner 1 (T8)", "arco", 12.0, -52.6, None, 11),
        ("Recta T8-T9", "recta", None, None, 3.00, 3),
        ("Degner 2 (T9)", "arco", 11.0, -93.7, None, 19),
        ("Recta T9-T10", "recta", None, None, 4.01, 3),
        ("Curva 10", "arco", 25.0, -38.9, None, 8),
        ("Recta T10-T11", "recta", None, None, 10.69, 3),
        ("Hairpin (T11)", "arco", 11.0, 87.0, None, 18),
        ("Recta T11-T12", "recta", None, None, 6.68, 3),
        ("200R (T12)", "arco", 20.0, -85.3, None, 18),
        ("Recta T12-T13", "recta", None, None, 5.34, 3),
        ("Spoon (T13)", "arco", 13.0, 39.0, None, 8),
        ("Recta T13-T14", "recta", None, None, 4.01, 3),
        ("Spoon (T14)", "arco", 11.0, 66.0, None, 14),
        ("Recta trasera", "recta", None, None, 38.40, 10),
        ("130R (T15)", "arco", 20.0, 32.0, None, 7),
        ("Recta T15-T16", "recta", None, None, 9.35, 3),
        ("Casio Triangle (T16)", "arco", 11.0, -99.0, None, 20),
        ("Recta T16-T17", "recta", None, None, 3.00, 3),
        ("Casio Triangle (T17)", "arco", 12.0, 42.0, None, 9),
        ("Recta T17-T18", "recta", None, None, 4.01, 3),
        ("Curva 18", "arco", 13.0, -104.2, None, 21),
    ]
    libres = ['Recta principal', 'Recta T7-T8']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_japon = _hitos(pista, tramos_def, _tramos, [
        "First Curve (T1)",
        "First Curve (T2)",
        "S Curves (T3)",
        "S Curves (T4)",
        "S Curves (T5)",
        "S Curves (T6)",
        "Dunlop (T7)",
        "Degner 1 (T8)",
        "Degner 2 (T9)",
        "Curva 10",
        "Hairpin (T11)",
        "200R (T12)",
        "Spoon (T13)",
        "Spoon (T14)",
        "130R (T15)",
        "Casio Triangle (T16)",
        "Casio Triangle (T17)",
        "Curva 18",
    ])
    return pista


def pista_barein(semiancho: float = 5.0) -> Pista:
    """Sakhir (Baréin): 5412 m reales,
    15 curvas, 57 vueltas.

    Aproximación a escala 0.17816 (964.06 m en sim,
    348 vértices, radio mínimo 12 m,
    separación entre piernas 18.06 m). Las dos
    rectas libres del cierre 2x2 son 'Recta principal' (195.91 m)
    y 'Recta T13-T14' (113.66 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, None, None),
        ("Michael Schumacher (T1)", "arco", 12.0, -94.7, None, 19),
        ("Recta T1-T2", "recta", None, None, 9.00, 3),
        ("Curva 2", "arco", 14.0, 63.0, None, 13),
        ("Recta T2-T3", "recta", None, None, 22.87, 6),
        ("Curva 3", "arco", 40.0, -34.3, None, 7),
        ("Recta T3-T4", "recta", None, None, 17.37, 5),
        ("Curva 4", "arco", 14.0, -94.5, None, 19),
        ("Recta T4-T5", "recta", None, None, 18.29, 5),
        ("Curva 5", "arco", 45.0, 20.0, None, 5),
        ("Recta T5-T6", "recta", None, None, 15.73, 4),
        ("Curva 6", "arco", 25.0, -89.8, None, 18),
        ("Recta T6-T7", "recta", None, None, 25.16, 7),
        ("Curva 7", "arco", 25.0, 61.0, None, 13),
        ("Recta T7-T8", "recta", None, None, 19.61, 5),
        ("Curva 8 (horquilla)", "arco", 12.0, -94.5, None, 19),
        ("Recta T8-T9", "recta", None, None, 39.13, 10),
        ("Curva 9", "arco", 22.0, 58.0, None, 12),
        ("Recta T9-T10", "recta", None, None, 22.01, 6),
        ("Curva 10", "arco", 13.0, 80.0, None, 17),
        ("Recta trasera", "recta", None, None, 22.72, 6),
        ("Curva 11", "arco", 20.0, 80.0, None, 17),
        ("Recta T11-T12", "recta", None, None, 28.78, 8),
        ("Curva 12", "arco", 30.0, -94.5, None, 19),
        ("Recta T12-T13", "recta", None, None, 9.45, 3),
        ("Curva 13", "arco", 18.0, -94.5, None, 19),
        ("Recta T13-T14", "recta", None, None, None, None),
        ("Curva 14", "arco", 14.0, -94.5, None, 19),
        ("Recta T14-T15", "recta", None, None, 34.25, 9),
        ("Curva 15", "arco", 30.0, -30.7, None, 7),
    ]
    libres = ['Recta principal', 'Recta T13-T14']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_barein = _hitos(pista, tramos_def, _tramos, [
        "Michael Schumacher (T1)",
        "Curva 2",
        "Curva 3",
        "Curva 4",
        "Curva 5",
        "Curva 6",
        "Curva 7",
        "Curva 8 (horquilla)",
        "Curva 9",
        "Curva 10",
        "Curva 11",
        "Curva 12",
        "Curva 13",
        "Curva 14",
        "Curva 15",
    ])
    return pista


def pista_arabia(semiancho: float = 5.0) -> Pista:
    """Yeda (Arabia Saudí): 6174 m reales,
    27 curvas, 50 vueltas.

    Aproximación a escala 0.17816 (1099.78 m en sim,
    489 vértices, radio mínimo 12 m,
    separación entre piernas 22.46 m). Las dos
    rectas libres del cierre 2x2 son 'Recta T9-T10' (80.70 m)
    y 'Recta T26-T27' (116.24 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, 29.58, 8),
        ("Curva 1", "arco", 14.0, -105.4, None, 22),
        ("Recta T1-T2", "recta", None, None, 3.55, 3),
        ("Curva 2", "arco", 12.0, 129.0, None, 26),
        ("Recta T2-T3", "recta", None, None, 52.90, 14),
        ("Curva 3", "arco", 15.0, -31.3, None, 7),
        ("Recta T3-T4", "recta", None, None, 17.89, 5),
        ("Curva 4", "arco", 18.0, -72.0, None, 15),
        ("Recta T4-T5", "recta", None, None, 5.34, 3),
        ("Curva 5", "arco", 15.0, 109.0, None, 22),
        ("Recta T5-T6", "recta", None, None, 39.53, 10),
        ("Curva 6", "arco", 15.0, -56.3, None, 12),
        ("Recta T6-T7", "recta", None, None, 6.78, 3),
        ("Curva 7", "arco", 15.0, -41.7, None, 9),
        ("Recta T7-T8", "recta", None, None, 4.01, 3),
        ("Curva 8", "arco", 15.0, 57.0, None, 12),
        ("Recta T8-T9", "recta", None, None, 15.50, 4),
        ("Curva 9", "arco", 15.0, 70.0, None, 15),
        ("Recta T9-T10", "recta", None, None, None, None),
        ("Curva 10", "arco", 20.0, -67.8, None, 14),
        ("Recta T10-T11", "recta", None, None, 16.81, 5),
        ("Curva 11", "arco", 15.0, 17.0, None, 4),
        ("Recta T11-T12", "recta", None, None, 27.07, 7),
        ("Curva 12", "arco", 15.0, -18.8, None, 4),
        ("Recta T12-T13", "recta", None, None, 14.02, 4),
        ("Curva 13 (peraltada)", "arco", 16.0, -166.9, None, 34),
        ("Recta T13-T14", "recta", None, None, 26.29, 7),
        ("Curva 14", "arco", 18.0, 60.0, None, 13),
        ("Recta T14-T15", "recta", None, None, 4.01, 3),
        ("Curva 15", "arco", 15.0, -30.3, None, 7),
        ("Recta T15-T16", "recta", None, None, 5.34, 3),
        ("Curva 16", "arco", 18.0, 79.0, None, 16),
        ("Recta T16-T17", "recta", None, None, 5.34, 3),
        ("Curva 17", "arco", 20.0, -73.0, None, 15),
        ("Recta T17-T18", "recta", None, None, 5.34, 3),
        ("Curva 18", "arco", 15.0, -34.4, None, 7),
        ("Recta T18-T19", "recta", None, None, 20.68, 6),
        ("Curva 19", "arco", 15.0, 28.0, None, 6),
        ("Recta T19-T20", "recta", None, None, 4.63, 3),
        ("Curva 20", "arco", 15.0, -38.6, None, 8),
        ("Recta T20-T21", "recta", None, None, 45.56, 12),
        ("Curva 21", "arco", 15.0, 48.0, None, 10),
        ("Recta T21-T22", "recta", None, None, 5.34, 3),
        ("Curva 22", "arco", 18.0, -68.9, None, 14),
        ("Recta T22-T23", "recta", None, None, 39.07, 10),
        ("Curva 23", "arco", 15.0, 40.0, None, 9),
        ("Recta T23-T24", "recta", None, None, 15.82, 4),
        ("Curva 24", "arco", 15.0, 39.0, None, 8),
        ("Recta T24-T25", "recta", None, None, 6.68, 3),
        ("Curva 25", "arco", 15.0, -43.8, None, 9),
        ("Recta T25-T26", "recta", None, None, 21.55, 6),
        ("Curva 26", "arco", 15.0, -41.7, None, 9),
        ("Recta T26-T27", "recta", None, None, None, None),
        ("Curva 27 (final)", "arco", 13.0, -145.0, None, 30),
    ]
    libres = ['Recta T9-T10', 'Recta T26-T27']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_arabia = _hitos(pista, tramos_def, _tramos, [
        "Curva 1",
        "Curva 2",
        "Curva 3",
        "Curva 4",
        "Curva 5",
        "Curva 6",
        "Curva 7",
        "Curva 8",
        "Curva 9",
        "Curva 10",
        "Curva 11",
        "Curva 12",
        "Curva 13 (peraltada)",
        "Curva 14",
        "Curva 15",
        "Curva 16",
        "Curva 17",
        "Curva 18",
        "Curva 19",
        "Curva 20",
        "Curva 21",
        "Curva 22",
        "Curva 23",
        "Curva 24",
        "Curva 25",
        "Curva 26",
        "Curva 27 (final)",
    ])
    return pista


def pista_miami(semiancho: float = 5.0) -> Pista:
    """Miami (Estados Unidos): 5412 m reales,
    19 curvas, 57 vueltas.

    Aproximación a escala 0.17816 (964.10 m en sim,
    413 vértices, radio mínimo 12 m,
    separación entre piernas 23.92 m). Las dos
    rectas libres del cierre 2x2 son 'Recta T8-T9' (107.00 m)
    y 'Recta T10-T11' (85.34 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, 24.76, 7),
        ("Curva 1", "arco", 13.0, 90.5, None, 19),
        ("Recta T1-T2", "recta", None, None, 12.85, 4),
        ("Curva 2", "arco", 18.0, -65.0, None, 14),
        ("Recta T2-T3", "recta", None, None, 19.46, 5),
        ("Curva 3", "arco", 16.0, 90.5, None, 19),
        ("Recta T3-T4", "recta", None, None, 14.97, 4),
        ("Curva 4", "arco", 20.0, -70.0, None, 15),
        ("Recta T4-T5", "recta", None, None, 17.27, 5),
        ("Curva 5", "arco", 18.0, 84.5, None, 17),
        ("Recta T5-T6", "recta", None, None, 20.12, 6),
        ("Curva 6", "arco", 20.0, -59.0, None, 12),
        ("Recta T6-T7", "recta", None, None, 15.71, 4),
        ("Curva 7", "arco", 15.0, -90.0, None, 19),
        ("Recta T7-T8", "recta", None, None, 25.50, 7),
        ("Curva 8", "arco", 16.0, -85.0, None, 18),
        ("Recta T8-T9", "recta", None, None, None, None),
        ("Curva 9", "arco", 40.0, 21.1, None, 5),
        ("Recta T9-T10", "recta", None, None, 73.01, 19),
        ("Curva 10", "arco", 30.0, -40.0, None, 9),
        ("Recta T10-T11", "recta", None, None, None, None),
        ("Curva 11", "arco", 12.0, -90.0, None, 19),
        ("Recta T11-T12", "recta", None, None, 19.98, 5),
        ("Curva 12", "arco", 12.0, 90.5, None, 19),
        ("Recta T12-T13", "recta", None, None, 19.71, 5),
        ("Curva 13", "arco", 16.0, -62.0, None, 13),
        ("Recta T13-T14", "recta", None, None, 16.56, 5),
        ("Chicane (T14)", "arco", 12.0, -90.0, None, 19),
        ("Recta T14-T15", "recta", None, None, 8.89, 3),
        ("Chicane (T15)", "arco", 13.0, 90.5, None, 19),
        ("Recta T15-T16", "recta", None, None, 13.47, 4),
        ("Chicane (T16)", "arco", 13.0, -90.0, None, 19),
        ("Recta trasera", "recta", None, None, 34.34, 9),
        ("Curva 17 (horquilla)", "arco", 12.0, -90.0, None, 19),
        ("Recta T17-T18", "recta", None, None, 23.36, 6),
        ("Curva 18", "arco", 20.0, 60.3, None, 13),
        ("Recta T18-T19", "recta", None, None, 16.43, 5),
        ("Curva 19", "arco", 20.0, -57.0, None, 12),
    ]
    libres = ['Recta T8-T9', 'Recta T10-T11']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_miami = _hitos(pista, tramos_def, _tramos, [
        "Curva 1",
        "Curva 2",
        "Curva 3",
        "Curva 4",
        "Curva 5",
        "Curva 6",
        "Curva 7",
        "Curva 8",
        "Curva 9",
        "Curva 10",
        "Curva 11",
        "Curva 12",
        "Curva 13",
        "Chicane (T14)",
        "Chicane (T15)",
        "Chicane (T16)",
        "Curva 17 (horquilla)",
        "Curva 18",
        "Curva 19",
    ])
    return pista


def pista_canada(semiancho: float = 5.0) -> Pista:
    """Montreal (Canadá): 4361 m reales,
    14 curvas, 70 vueltas.

    Aproximación a escala 0.17816 (776.85 m en sim,
    325 vértices, radio mínimo 11 m,
    separación entre piernas 20.03 m). Las dos
    rectas libres del cierre 2x2 son 'Recta T9-T10' (63.74 m)
    y 'Recta trasera' (54.21 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, 37.87, 10),
        ("Senna (T1)", "arco", 14.0, 73.0, None, 15),
        ("Recta T1-T2", "recta", None, None, 15.09, 4),
        ("Senna (T2)", "arco", 12.0, -164.6, None, 33),
        ("Recta T2-T3", "recta", None, None, 16.51, 5),
        ("Curva 3", "arco", 20.0, -75.2, None, 16),
        ("Recta T3-T4", "recta", None, None, 15.94, 4),
        ("Curva 4", "arco", 18.0, 56.0, None, 12),
        ("Recta T4-T5", "recta", None, None, 15.73, 4),
        ("Curva 5", "arco", 30.0, -64.7, None, 13),
        ("Recta T5-T6", "recta", None, None, 35.68, 9),
        ("Curva 6", "arco", 14.0, 100.0, None, 21),
        ("Recta T6-T7", "recta", None, None, 13.34, 4),
        ("Curva 7", "arco", 16.0, -105.8, None, 22),
        ("Recta T7-T8", "recta", None, None, 37.59, 10),
        ("Pont de la Concorde (T8)", "arco", 25.0, -83.5, None, 17),
        ("Recta T8-T9", "recta", None, None, 30.20, 8),
        ("Curva 9", "arco", 20.0, 71.0, None, 15),
        ("Recta T9-T10", "recta", None, None, None, None),
        ("L'Epingle (T10)", "arco", 11.0, -164.6, None, 33),
        ("Recta T10-T11", "recta", None, None, 38.14, 10),
        ("Curva 11", "arco", 50.0, 21.0, None, 5),
        ("Recta T11-T12", "recta", None, None, 48.01, 13),
        ("Curva 12", "arco", 60.0, -10.6, None, 3),
        ("Recta trasera", "recta", None, None, None, None),
        ("Muro de los Campeones (T13)", "arco", 14.0, -87.0, None, 18),
        ("Recta T13-T14", "recta", None, None, 9.08, 3),
        ("Muro de los Campeones (T14)", "arco", 14.0, 75.0, None, 16),
    ]
    libres = ['Recta T9-T10', 'Recta trasera']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_canada = _hitos(pista, tramos_def, _tramos, [
        "Senna (T1)",
        "Senna (T2)",
        "Curva 3",
        "Curva 4",
        "Curva 5",
        "Curva 6",
        "Curva 7",
        "Pont de la Concorde (T8)",
        "Curva 9",
        "L'Epingle (T10)",
        "Curva 11",
        "Curva 12",
        "Muro de los Campeones (T13)",
        "Muro de los Campeones (T14)",
    ])
    return pista


def pista_espana(semiancho: float = 5.0) -> Pista:
    """Barcelona-Catalunya (España): 4657 m reales,
    14 curvas, 66 vueltas.

    Aproximación a escala 0.17816 (829.56 m en sim,
    353 vértices, radio mínimo 11 m,
    separación entre piernas 24.46 m). Las dos
    rectas libres del cierre 2x2 son 'Recta principal' (236.29 m)
    y 'Recta trasera' (118.98 m).
    """
    tramos_def = [
        ("Recta principal", "recta", None, None, None, None),
        ("Elf (T1)", "arco", 12.0, -98.7, None, 20),
        ("Recta T1-T2", "recta", None, None, 3.21, 3),
        ("Curva 2", "arco", 15.0, 70.0, None, 15),
        ("Recta T2-T3", "recta", None, None, 9.35, 3),
        ("Renault (T3)", "arco", 18.0, -98.7, None, 20),
        ("Recta T3-T4", "recta", None, None, 5.34, 3),
        ("Repsol (T4)", "arco", 12.0, -98.7, None, 20),
        ("Recta T4-T5", "recta", None, None, 50.90, 13),
        ("Seat (T5)", "arco", 11.0, 70.0, None, 15),
        ("Recta T5-T6", "recta", None, None, 4.01, 3),
        ("Curva 6", "arco", 25.0, 33.0, None, 7),
        ("Recta T6-T7", "recta", None, None, 5.34, 3),
        ("Curva 7", "arco", 13.0, 70.0, None, 15),
        ("Recta T7-T8", "recta", None, None, 4.01, 3),
        ("Curva 8", "arco", 22.0, -52.2, None, 11),
        ("Recta T8-T9", "recta", None, None, 6.68, 3),
        ("Campsa (T9)", "arco", 20.0, -98.7, None, 20),
        ("Recta trasera", "recta", None, None, None, None),
        ("La Caixa (T10)", "arco", 11.0, 70.0, None, 15),
        ("Recta T10-T11", "recta", None, None, 3.21, 3),
        ("Curva 11", "arco", 13.0, 70.0, None, 15),
        ("Recta T11-T12", "recta", None, None, 4.01, 3),
        ("Curva 12", "arco", 13.0, -98.7, None, 20),
        ("Recta T12-T13", "recta", None, None, 9.35, 3),
        ("New Holland (T13)", "arco", 22.0, -98.7, None, 20),
        ("Recta T13-T14", "recta", None, None, 59.47, 15),
        ("New Holland (T14)", "arco", 18.0, -98.7, None, 20),
    ]
    libres = ['Recta principal', 'Recta trasera']
    pista, _res, _det, _tramos, _residuo = _construir_desde_tabla(
        tramos_def, libres, 0.0, semiancho=semiancho
    )
    pista.curvas_espana = _hitos(pista, tramos_def, _tramos, [
        "Elf (T1)",
        "Curva 2",
        "Renault (T3)",
        "Repsol (T4)",
        "Seat (T5)",
        "Curva 6",
        "Curva 7",
        "Curva 8",
        "Campsa (T9)",
        "La Caixa (T10)",
        "Curva 11",
        "Curva 12",
        "New Holland (T13)",
        "New Holland (T14)",
    ])
    return pista


REGISTRO_PISTAS: dict = {
    "australia": {
        "nombre": "Albert Park",
        "pais": "Australia",
        "longitud_real_m": 5278,
        "curvas": 14,
        "vueltas": 58,
        "constructor": pista_australia,
    },
    "china": {
        "nombre": "Shanghái",
        "pais": "China",
        "longitud_real_m": 5451,
        "curvas": 16,
        "vueltas": 56,
        "constructor": pista_china,
    },
    "japon": {
        "nombre": "Suzuka",
        "pais": "Japón",
        "longitud_real_m": 5807,
        "curvas": 18,
        "vueltas": 53,
        "constructor": pista_japon,
    },
    "barein": {
        "nombre": "Sakhir",
        "pais": "Baréin",
        "longitud_real_m": 5412,
        "curvas": 15,
        "vueltas": 57,
        "constructor": pista_barein,
    },
    "arabia": {
        "nombre": "Yeda",
        "pais": "Arabia Saudí",
        "longitud_real_m": 6174,
        "curvas": 27,
        "vueltas": 50,
        "constructor": pista_arabia,
    },
    "miami": {
        "nombre": "Miami",
        "pais": "Estados Unidos",
        "longitud_real_m": 5412,
        "curvas": 19,
        "vueltas": 57,
        "constructor": pista_miami,
    },
    "canada": {
        "nombre": "Montreal",
        "pais": "Canadá",
        "longitud_real_m": 4361,
        "curvas": 14,
        "vueltas": 70,
        "constructor": pista_canada,
    },
    "espana": {
        "nombre": "Barcelona-Catalunya",
        "pais": "España",
        "longitud_real_m": 4657,
        "curvas": 14,
        "vueltas": 66,
        "constructor": pista_espana,
    },
}
