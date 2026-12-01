"""Pistas de Fórmula 1, grupo C: Singapur, COTA, México, Interlagos, Las Vegas, Lusail y Yas Marina.

Aproximaciones a escala 0.17816 (la misma que pista_monaco: longitud_sim =
longitud_real_m × 0.17816, ~1:5.6), construidas a mano con arcos circulares y rectas
(_arco, _recta, _anexar_tramo_arco de .pista), continuidad de tangente C1 en todos
los empalmes, recorrido en sentido horario (visto con +Y hacia arriba), salida en
(0, 0) con rumbo 0° (este) y cierre exacto resolviendo un sistema 2x2 para dos rectas
de longitud libre, exactamente como pista_monaco de neuro_engine.pista.

Son APROXIMACIONES, no el trazo GPS real: los radios y las rectas se redondean a
valores limpios y las separaciones entre tramos se exageran donde el trazado real, a
esta escala, quedaría más estrecho que el propio ancho de la pista (10 m con el
semiancho por defecto). En los circuitos cuyo sentido real es antihorario (todos
salvo México y Lusail), la aproximación va en sentido horario y la izquierda y la
derecha van espejadas; el orden de las curvas en la vuelta es el real.

Cada constructor devuelve una Pista con el atributo curvas_<clave>: una tupla de pares
(nombre, s) con el nombre de cada curva y su posición de inicio en longitud de arco s
(metros), en orden de recorrido.

REGISTRO_PISTAS reúne los metadatos de cada pista: nombre, país, longitud real,
número de curvas, vueltas de carrera real (formato ~305 km) y constructor. El formato
corto de 10 vueltas para vídeos es la constante global VUELTAS_CORTO: no va por
pista, el cargador la aplica como formato "corto" frente al "real".
"""

from __future__ import annotations

import math

import numpy as np

from .pista import Pista, _anexar_tramo_arco, _recta

ESCALA_F1: float = 0.17816
"""Factor de escala de las aproximaciones F1 (longitud_sim = longitud_real_m × 0.17816)."""

VUELTAS_CORTO: int = 10
"""Vueltas del formato corto para vídeos (constante global, no por pista)."""

_TOL_CIERRE: float = 1e-6


def _construir_circuito(
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]],
    libres: list[str],
    rumbo0_deg: float = 0.0,
    semiancho: float = 5.0,
) -> tuple[Pista, dict[str, float]]:
    """Construye un circuito cerrado con la técnica exacta de pista_monaco.

    Dos fases, idénticas a las de neuro_engine.pista.pista_monaco:

    1. Cierre exacto: se simula el trazado con las rectas libres en longitud 0
       (arcos con n=2: solo importan sus extremos) y se resuelve un sistema lineal
       2x2 para las longitudes de las dos rectas libres, de modo que el trazado
       termina exactamente en (0, 0). La suma de barridos de los arcos es
       exactamente -360° (recorrido horario), así que la tangente de llegada
       coincide con la de salida.
    2. Construcción con muestreo: se empalman los tramos extremo a extremo (~1 punto
       cada 5° en arcos y ~1 cada 4 m en rectas) y se registra la posición s de
       inicio de cada tramo en el acumulado real de la polilínea.

    Args:
        tramos_def: Tabla de tramos en orden de recorrido: (nombre, kind, radio,
            barrido_deg, longitud, n). kind es "recta" (longitud en metros; None si
            es libre, resuelta por el cierre 2x2) o "arco" (barrido en grados,
            negativo = derecha, positivo = izquierda, y radio en metros).
        libres: Nombres de las dos rectas de longitud libre (deben aparecer en
            tramos_def como rectas con longitud=None).
        rumbo0_deg: Rumbo inicial en grados (0° = este).
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Tupla (pista, s_por_tramo) con la instancia cerrada y válida de Pista y un
        diccionario {nombre_tramo: s_inicio} con la longitud de arco acumulada al
        inicio de cada tramo.

    Raises:
        ValueError: Si el sistema de cierre es casi singular (|det| < 0.2) o da
            longitudes no positivas para las rectas libres.
    """
    rumbo0 = math.radians(rumbo0_deg)

    # Fase 1: cierre exacto con las rectas libres en longitud 0.
    x, y, rumbo = 0.0, 0.0, rumbo0
    rumbos_libres: dict[str, float] = {}
    for nombre, kind, radio, barrido, longitud, _ in tramos_def:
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
    if abs(float(np.linalg.det(matriz))) < 0.2:
        raise ValueError(
            "El sistema de cierre es casi singular "
            f"(det={float(np.linalg.det(matriz)):.3g})."
        )
    solucion = np.linalg.solve(matriz, np.array([-x, -y], dtype=np.float64))
    longitudes_libres = {libres[0]: float(solucion[0]), libres[1]: float(solucion[1])}
    for nombre, valor in longitudes_libres.items():
        if valor <= 0.0:
            raise ValueError(
                f"El cierre da longitud no positiva para {nombre}: {valor:.3f} m."
            )

    # Fase 2: construcción con muestreo.
    tramos: list[np.ndarray] = []
    x, y, rumbo = 0.0, 0.0, rumbo0
    for nombre, kind, radio, barrido, longitud, n in tramos_def:
        if kind == "recta":
            if nombre in libres:
                longitud = longitudes_libres[nombre]
                n_muestras = max(3, int(float(longitud) / 4.0) + 1)
            else:
                assert longitud is not None and n is not None
                n_muestras = n
            x_fin = x + float(longitud) * math.cos(rumbo)
            y_fin = y + float(longitud) * math.sin(rumbo)
            tramos.append(_recta((x, y), (x_fin, y_fin), n_muestras))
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

    # Posición s de inicio de cada tramo, como en pista_monaco: el vértice de
    # inicio del tramo k es el último vértice mantenido antes de ese tramo.
    indice_por_tramo: dict[str, int] = {}
    mantenidos = 0
    for k, (nombre, _, _, _, _, _) in enumerate(tramos_def):
        if k == 0:
            indice_por_tramo[nombre] = 0
        else:
            indice_por_tramo[nombre] = mantenidos - 1
        mantenidos += len(tramos[k]) - (1 if k > 0 else 0)

    s_por_tramo = {
        nombre: float(pista.acumulado[idx]) for nombre, idx in indice_por_tramo.items()
    }
    return pista, s_por_tramo


def pista_singapur(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Marina Bay Street Circuit (Singapur, 4 940 m, 19 curvas, trazado 2023+). Recorrido horario (el real es antihorario: izquierda y derecha van espejadas). La recta de 71 m tras la Curva 15 es el tramo que sustituyó a las curvas 16-19 del trazado anterior (397.9 m reales). Secciones: Curvas 1-3, Memorial (Curva 7) y Anderson Bridge (Curva 13).

    Longitud total ~879.02 m (~306 vértices), radio mínimo 13 m, 19 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 14» (~64.3 m) y «Recta tras Curva 17» (~24.6 m).

    La instancia devuelta lleva el atributo curvas_singapur: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 158.8, 40),
        ('Curva 1', "arco", 13.0, -55.0, None, 12),
        ('Recta tras Curva 1', "recta", None, None, 23.0, 6),
        ('Curva 2', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 2', "recta", None, None, 18.4, 5),
        ('Curva 3', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 3', "recta", None, None, 27.6, 7),
        ('Curva 4', "arco", 13.0, -50.0, None, 11),
        ('Recta tras Curva 4', "recta", None, None, 34.5, 9),
        ('Curva 5', "arco", 18.0, 35.0, None, 8),
        ('Recta tras Curva 5', "recta", None, None, 23.0, 6),
        ('Curva 6', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 6', "recta", None, None, 27.6, 7),
        ('Curva 7 (Memorial)', "arco", 13.0, -50.0, None, 11),
        ('Recta tras Curva 7', "recta", None, None, 32.2, 9),
        ('Curva 8', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 8', "recta", None, None, 23.0, 6),
        ('Curva 9', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 9', "recta", None, None, 27.6, 7),
        ('Curva 10', "arco", 13.0, -40.0, None, 9),
        ('Recta tras Curva 10', "recta", None, None, 23.0, 6),
        ('Curva 11', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 11', "recta", None, None, 18.4, 5),
        ('Curva 12', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 12', "recta", None, None, 27.6, 7),
        ('Curva 13 (Anderson Bridge)', "arco", 13.0, -40.0, None, 9),
        ('Recta tras Curva 13', "recta", None, None, 27.6, 7),
        ('Curva 14', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 14', "recta", None, None, None, None),
        ('Curva 15', "arco", 16.0, 30.0, None, 7),
        ('Recta nueva (ex curvas 16-19)', "recta", None, None, 71.0, 18),
        ('Curva 16', "arco", 13.0, -45.0, None, 10),
        ('Recta tras Curva 16', "recta", None, None, 23.0, 6),
        ('Curva 17', "arco", 16.0, -20.0, None, 5),
        ('Recta tras Curva 17', "recta", None, None, None, None),
        ('Curva 18', "arco", 14.0, -20.0, None, 5),
        ('Recta tras Curva 18', "recta", None, None, 23.0, 6),
        ('Curva 19', "arco", 14.0, -45.0, None, 10),
    ]
    libres = ['Recta tras Curva 14', 'Recta tras Curva 17']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_singapur = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1', 'Curva 2', 'Curva 3', 'Curva 4', 'Curva 5', 'Curva 6', 'Curva 7 (Memorial)', 'Curva 8', 'Curva 9', 'Curva 10', 'Curva 11', 'Curva 12', 'Curva 13 (Anderson Bridge)', 'Curva 14', 'Curva 15', 'Curva 16', 'Curva 17', 'Curva 18', 'Curva 19'])  # type: ignore[attr-defined]
    return pista


def pista_estados_unidos(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Circuit of the Americas (Austin, 5 513 m, 20 curvas). Recorrido horario (el real es antihorario). Curva 1 en subida; esses de las Curvas 3-6 inspiradas en Silverstone (Maggotts/Becketts); horquilla de la Curva 11; recta trasera de 120 m sim; multiápex de la Curva 15 inspirado en la Curva 8 de Estambul.

    Longitud total ~984.27 m (~349 vértices), radio mínimo 12 m, 20 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 3» (~25.5 m) y «Recta tras Curva 16» (~7.8 m).

    La instancia devuelta lleva el atributo curvas_estados_unidos: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 103.0, 26),
        ('Curva 1 (subida)', "arco", 14.0, -55.0, None, 12),
        ('Recta tras Curva 1', "recta", None, None, 19.6, 5),
        ('Curva 2', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 2', "recta", None, None, 16.3, 5),
        ('Curva 3 (esses)', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 3', "recta", None, None, None, None),
        ('Curva 4 (esses)', "arco", 16.0, 45.0, None, 10),
        ('Recta tras Curva 4', "recta", None, None, 16.3, 5),
        ('Curva 5 (esses)', "arco", 15.0, -25.0, None, 6),
        ('Recta tras Curva 5', "recta", None, None, 64.6, 17),
        ('Curva 6 (esses)', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 6', "recta", None, None, 6.1, 3),
        ('Curva 7', "arco", 14.0, -35.0, None, 8),
        ('Recta tras Curva 7', "recta", None, None, 22.8, 6),
        ('Curva 8', "arco", 16.0, -25.0, None, 6),
        ('Recta tras Curva 8', "recta", None, None, 19.6, 5),
        ('Curva 9', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 9', "recta", None, None, 6.1, 3),
        ('Curva 10', "arco", 13.0, -35.0, None, 8),
        ('Recta tras Curva 10', "recta", None, None, 50.2, 13),
        ('Curva 11 (horquilla)', "arco", 12.0, -130.0, None, 27),
        ('Recta trasera', "recta", None, None, 120.0, 31),
        ('Curva 12', "arco", 14.0, -25.0, None, 6),
        ('Recta tras Curva 12', "recta", None, None, 129.9, 33),
        ('Curva 13', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 13', "recta", None, None, 111.4, 28),
        ('Curva 14', "arco", 14.0, -35.0, None, 8),
        ('Recta tras Curva 14', "recta", None, None, 16.3, 5),
        ('Curva 15 (multiápex, Turn 8 de Estambul)', "arco", 20.0, -80.0, None, 17),
        ('Recta tras Curva 15', "recta", None, None, 10.8, 3),
        ('Curva 16', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 16', "recta", None, None, None, None),
        ('Curva 17', "arco", 15.0, -25.0, None, 6),
        ('Recta tras Curva 17', "recta", None, None, 16.3, 5),
        ('Curva 18', "arco", 15.0, -20.0, None, 5),
        ('Recta tras Curva 18', "recta", None, None, 6.1, 3),
        ('Curva 19', "arco", 14.0, -20.0, None, 5),
        ('Recta tras Curva 19', "recta", None, None, 6.1, 3),
        ('Curva 20', "arco", 14.0, -40.0, None, 9),
    ]
    libres = ['Recta tras Curva 3', 'Recta tras Curva 16']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_estados_unidos = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1 (subida)', 'Curva 2', 'Curva 3 (esses)', 'Curva 4 (esses)', 'Curva 5 (esses)', 'Curva 6 (esses)', 'Curva 7', 'Curva 8', 'Curva 9', 'Curva 10', 'Curva 11 (horquilla)', 'Curva 12', 'Curva 13', 'Curva 14', 'Curva 15 (multiápex, Turn 8 de Estambul)', 'Curva 16', 'Curva 17', 'Curva 18', 'Curva 19', 'Curva 20'])  # type: ignore[attr-defined]
    return pista


def pista_mexico(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Autódromo Hermanos Rodríguez (Ciudad de México, 4 304 m, 17 curvas). Recorrido horario, como el real. Foro Sol (Curvas 12-15) y Peraltada (Curva 17, R = 22 m, la más abierta del grupo C).

    Longitud total ~766.22 m (~271 vértices), radio mínimo 12 m, 17 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 10» (~60.2 m) y «Recta tras Curva 14» (~85.2 m).

    La instancia devuelta lleva el atributo curvas_mexico: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 140.1, 36),
        ('Curva 1', "arco", 14.0, -65.0, None, 14),
        ('Recta tras Curva 1', "recta", None, None, 23.5, 6),
        ('Curva 2', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 2', "recta", None, None, 19.6, 5),
        ('Curva 3', "arco", 15.0, -45.0, None, 10),
        ('Recta tras Curva 3', "recta", None, None, 27.4, 7),
        ('Curva 4', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 4', "recta", None, None, 23.5, 6),
        ('Curva 5', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 5', "recta", None, None, 19.6, 5),
        ('Curva 6', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 6', "recta", None, None, 27.4, 7),
        ('Curva 7', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 7', "recta", None, None, 23.5, 6),
        ('Curva 8', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 8', "recta", None, None, 19.6, 5),
        ('Curva 9', "arco", 13.0, -45.0, None, 10),
        ('Recta tras Curva 9', "recta", None, None, 27.4, 7),
        ('Curva 10', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 10', "recta", None, None, None, None),
        ('Curva 11', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 11', "recta", None, None, 19.6, 5),
        ('Curva 12 (Foro Sol)', "arco", 12.0, -50.0, None, 11),
        ('Recta tras Curva 12', "recta", None, None, 15.7, 4),
        ('Curva 13 (Foro Sol)', "arco", 12.0, -45.0, None, 10),
        ('Recta tras Curva 13', "recta", None, None, 15.7, 4),
        ('Curva 14 (Foro Sol)', "arco", 15.0, 25.0, None, 6),
        ('Recta tras Curva 14', "recta", None, None, None, None),
        ('Curva 15 (Foro Sol)', "arco", 13.0, -40.0, None, 9),
        ('Recta tras Curva 15', "recta", None, None, 19.6, 5),
        ('Curva 16', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 16', "recta", None, None, 23.5, 6),
        ('Curva 17 (Peraltada)', "arco", 22.0, -40.0, None, 9),
    ]
    libres = ['Recta tras Curva 10', 'Recta tras Curva 14']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_mexico = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1', 'Curva 2', 'Curva 3', 'Curva 4', 'Curva 5', 'Curva 6', 'Curva 7', 'Curva 8', 'Curva 9', 'Curva 10', 'Curva 11', 'Curva 12 (Foro Sol)', 'Curva 13 (Foro Sol)', 'Curva 14 (Foro Sol)', 'Curva 15 (Foro Sol)', 'Curva 16', 'Curva 17 (Peraltada)'])  # type: ignore[attr-defined]
    return pista


def pista_brasil(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Autódromo José Carlos Pace, Interlagos (São Paulo, 4 309 m, 15 curvas). Recorrido horario (el real es antihorario). Senna S (Curvas 1-2), Ferradura (Curva 4), Laranjinha (Curvas 6-7), Pinheirinho (Curvas 8-9), Bico de Pato (Curva 10), Mergulho (Curvas 11-12), Junção (Curva 13) y Subida dos Boxes (Curvas 14-15).

    Longitud total ~767.82 m (~279 vértices), radio mínimo 12 m, 15 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 11» (~80.0 m) y «Recta tras Curva 13» (~99.8 m, la Subida dos Boxes).

    La instancia devuelta lleva el atributo curvas_brasil: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 139.2, 35),
        ('Curva 1 (Senna S)', "arco", 14.0, -60.0, None, 13),
        ('Recta tras Curva 1', "recta", None, None, 18.7, 5),
        ('Curva 2 (Senna S)', "arco", 15.0, 50.0, None, 11),
        ('Recta tras Curva 2', "recta", None, None, 26.2, 7),
        ('Curva 3 (Descida do Lago)', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 3', "recta", None, None, 22.5, 6),
        ('Curva 4 (Ferradura)', "arco", 13.0, -70.0, None, 15),
        ('Recta tras Curva 4', "recta", None, None, 26.2, 7),
        ('Curva 5', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 5', "recta", None, None, 18.7, 5),
        ('Curva 6 (Laranjinha)', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 6', "recta", None, None, 18.7, 5),
        ('Curva 7 (Laranjinha)', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 7', "recta", None, None, 22.5, 6),
        ('Curva 8 (Pinheirinho)', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 8', "recta", None, None, 18.7, 5),
        ('Curva 9 (Pinheirinho)', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 9', "recta", None, None, 22.5, 6),
        ('Curva 10 (Bico de Pato)', "arco", 12.0, -75.0, None, 16),
        ('Recta tras Curva 10', "recta", None, None, 22.5, 6),
        ('Curva 11 (Mergulho)', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 11', "recta", None, None, None, None),
        ('Curva 12 (Mergulho)', "arco", 17.0, 25.0, None, 6),
        ('Recta tras Curva 12', "recta", None, None, 26.2, 7),
        ('Curva 13 (Junção)', "arco", 13.0, -55.0, None, 12),
        ('Recta tras Curva 13', "recta", None, None, None, None),
        ('Curva 14 (Subida dos Boxes)', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 14', "recta", None, None, 30.0, 8),
        ('Curva 15 (Subida dos Boxes)', "arco", 15.0, -65.0, None, 14),
    ]
    libres = ['Recta tras Curva 11', 'Recta tras Curva 13']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_brasil = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1 (Senna S)', 'Curva 2 (Senna S)', 'Curva 3 (Descida do Lago)', 'Curva 4 (Ferradura)', 'Curva 5', 'Curva 6 (Laranjinha)', 'Curva 7 (Laranjinha)', 'Curva 8 (Pinheirinho)', 'Curva 9 (Pinheirinho)', 'Curva 10 (Bico de Pato)', 'Curva 11 (Mergulho)', 'Curva 12 (Mergulho)', 'Curva 13 (Junção)', 'Curva 14 (Subida dos Boxes)', 'Curva 15 (Subida dos Boxes)'])  # type: ignore[attr-defined]
    return pista


def pista_las_vegas(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Las Vegas Strip Circuit (6 201 m, 17 curvas). Recorrido horario (el real es antihorario). Strip de 300 m sim (el tramo real de Las Vegas Blvd ronda 1.9 km, unos 339 m sim: acortado para que el lazo cierre a escala); horquilla al final del Strip (Curva 14); Sphere (Curva 4).

    Longitud total ~1104.47 m (~363 vértices), radio mínimo 13 m, 17 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 2» (~38.2 m) y «Recta tras Curva 5» (~25.2 m).

    La instancia devuelta lleva el atributo curvas_las_vegas: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 256.6, 65),
        ('Curva 1', "arco", 14.0, -50.0, None, 11),
        ('Recta tras Curva 1', "recta", None, None, 22.6, 6),
        ('Curva 2', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 2', "recta", None, None, None, None),
        ('Curva 3', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 3', "recta", None, None, 22.6, 6),
        ('Curva 4 (Sphere)', "arco", 13.0, -50.0, None, 11),
        ('Recta tras Curva 4', "recta", None, None, 26.3, 7),
        ('Curva 5', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 5', "recta", None, None, None, None),
        ('Curva 6', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 6', "recta", None, None, 22.6, 6),
        ('Curva 7', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 7', "recta", None, None, 26.3, 7),
        ('Curva 8', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 8', "recta", None, None, 22.6, 6),
        ('Curva 9', "arco", 13.0, -45.0, None, 10),
        ('Recta tras Curva 9', "recta", None, None, 22.6, 6),
        ('Curva 10', "arco", 15.0, -30.0, None, 7),
        ('Recta tras Curva 10', "recta", None, None, 22.6, 6),
        ('Curva 11', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 11', "recta", None, None, 26.3, 7),
        ('Curva 12', "arco", 14.0, -35.0, None, 8),
        ('Recta tras Curva 12', "recta", None, None, 22.6, 6),
        ('Curva 13', "arco", 15.0, -25.0, None, 6),
        ('Strip (Las Vegas Blvd)', "recta", None, None, 300.0, 76),
        ('Curva 14 (horquilla final del Strip)', "arco", 13.0, -110.0, None, 23),
        ('Recta tras Curva 14', "recta", None, None, 22.6, 6),
        ('Curva 15', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 15', "recta", None, None, 22.6, 6),
        ('Curva 16', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 16', "recta", None, None, 26.3, 7),
        ('Curva 17', "arco", 14.0, -40.0, None, 9),
    ]
    libres = ['Recta tras Curva 2', 'Recta tras Curva 5']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_las_vegas = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1', 'Curva 2', 'Curva 3', 'Curva 4 (Sphere)', 'Curva 5', 'Curva 6', 'Curva 7', 'Curva 8', 'Curva 9', 'Curva 10', 'Curva 11', 'Curva 12', 'Curva 13', 'Curva 14 (horquilla final del Strip)', 'Curva 15', 'Curva 16', 'Curva 17'])  # type: ignore[attr-defined]
    return pista


def pista_catar(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Lusail International Circuit (5 419 m, 16 curvas). Recorrido horario, como el real. Trazado rápido y fluido, de curvas medias y rápidas; complejo rápido de las Curvas 12-14. Recta principal acortada respecto a la real (ronda 1.07 km).

    Longitud total ~965.51 m (~323 vértices), radio mínimo 14 m, 16 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 3» (~23.8 m) y «Recta tras Curva 15» (~25.1 m).

    La instancia devuelta lleva el atributo curvas_catar: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 110.5, 28),
        ('Curva 1', "arco", 15.0, -55.0, None, 12),
        ('Recta tras Curva 1', "recta", None, None, 46.6, 12),
        ('Curva 2', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 2', "recta", None, None, 46.6, 12),
        ('Curva 3', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 3', "recta", None, None, None, None),
        ('Curva 4', "arco", 14.0, -60.0, None, 13),
        ('Recta tras Curva 4', "recta", None, None, 46.6, 12),
        ('Curva 5', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 5', "recta", None, None, 46.6, 12),
        ('Curva 6', "arco", 15.0, -45.0, None, 10),
        ('Recta tras Curva 6', "recta", None, None, 54.4, 14),
        ('Curva 7', "arco", 14.0, -50.0, None, 11),
        ('Recta tras Curva 7', "recta", None, None, 46.6, 12),
        ('Curva 8', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 8', "recta", None, None, 46.6, 12),
        ('Curva 9', "arco", 14.0, -55.0, None, 12),
        ('Recta tras Curva 9', "recta", None, None, 54.4, 14),
        ('Curva 10', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 10', "recta", None, None, 46.6, 12),
        ('Curva 11', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 11', "recta", None, None, 46.6, 12),
        ('Curva 12', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 12', "recta", None, None, 54.4, 14),
        ('Curva 13', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 13', "recta", None, None, 46.6, 12),
        ('Curva 14', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 14', "recta", None, None, 46.6, 12),
        ('Curva 15', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 15', "recta", None, None, None, None),
        ('Curva 16', "arco", 15.0, -55.0, None, 12),
    ]
    libres = ['Recta tras Curva 3', 'Recta tras Curva 15']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_catar = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1', 'Curva 2', 'Curva 3', 'Curva 4', 'Curva 5', 'Curva 6', 'Curva 7', 'Curva 8', 'Curva 9', 'Curva 10', 'Curva 11', 'Curva 12', 'Curva 13', 'Curva 14', 'Curva 15', 'Curva 16'])  # type: ignore[attr-defined]
    return pista


def pista_abu_dabi(semiancho: float = 5.0) -> Pista:
    """Aproximación a escala 0.17816 del Yas Marina Circuit (Abu Dabi, 5 281 m, 16 curvas, trazado 2021+). Recorrido horario (el real es antihorario). Horquilla de la Curva 5; paso bajo el hotel (Curvas 6-7); puerto deportivo (Curva 9).

    Longitud total ~939.82 m (~323 vértices), radio mínimo 12 m, 16 curvas.
    Cierre exacto 2x2 en «Recta tras Curva 5» (~54.9 m) y «Recta tras Curva 10» (~24.9 m).

    La instancia devuelta lleva el atributo curvas_abu_dabi: una tupla de pares
    (nombre, s) con el nombre de cada curva y su posición de inicio en longitud
    de arco s (metros), en orden de recorrido.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto 5.0; la línea
            central no depende de él, solo los muros).

    Returns:
        Instancia cerrada y válida de Pista.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o da
            longitudes no positivas (no ocurre con estos parámetros; es una
            guarda de diseño).
    """
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ('Recta principal', "recta", None, None, 102.0, 26),
        ('Curva 1', "arco", 14.0, -50.0, None, 11),
        ('Recta tras Curva 1', "recta", None, None, 21.8, 6),
        ('Curva 2', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 2', "recta", None, None, 18.2, 5),
        ('Curva 3', "arco", 15.0, -45.0, None, 10),
        ('Recta tras Curva 3', "recta", None, None, 21.8, 6),
        ('Curva 4', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 4', "recta", None, None, 253.4, 64),
        ('Curva 5 (horquilla)', "arco", 12.0, -110.0, None, 23),
        ('Recta tras Curva 5', "recta", None, None, None, None),
        ('Curva 6 (hotel)', "arco", 16.0, 40.0, None, 9),
        ('Recta tras Curva 6', "recta", None, None, 14.6, 4),
        ('Curva 7 (hotel)', "arco", 15.0, -45.0, None, 10),
        ('Recta tras Curva 7', "recta", None, None, 21.8, 6),
        ('Curva 8', "arco", 17.0, 30.0, None, 7),
        ('Recta tras Curva 8', "recta", None, None, 25.5, 7),
        ('Curva 9 (puerto deportivo)', "arco", 14.0, -40.0, None, 9),
        ('Recta tras Curva 9', "recta", None, None, 21.8, 6),
        ('Curva 10', "arco", 15.0, -40.0, None, 9),
        ('Recta tras Curva 10', "recta", None, None, None, None),
        ('Curva 11', "arco", 16.0, 35.0, None, 8),
        ('Recta tras Curva 11', "recta", None, None, 21.8, 6),
        ('Curva 12', "arco", 14.0, -45.0, None, 10),
        ('Recta tras Curva 12', "recta", None, None, 18.6, 5),
        ('Curva 13', "arco", 15.0, -35.0, None, 8),
        ('Recta tras Curva 13', "recta", None, None, 21.8, 6),
        ('Curva 14', "arco", 16.0, 30.0, None, 7),
        ('Recta tras Curva 14', "recta", None, None, 94.9, 24),
        ('Curva 15', "arco", 14.0, -35.0, None, 8),
        ('Recta tras Curva 15', "recta", None, None, 25.5, 7),
        ('Curva 16', "arco", 14.0, -40.0, None, 9),
    ]
    libres = ['Recta tras Curva 5', 'Recta tras Curva 10']
    pista, s_por_tramo = _construir_circuito(tramos_def, libres, semiancho=semiancho)
    pista.curvas_abu_dabi = tuple((nombre, s_por_tramo[nombre]) for nombre in ['Curva 1', 'Curva 2', 'Curva 3', 'Curva 4', 'Curva 5 (horquilla)', 'Curva 6 (hotel)', 'Curva 7 (hotel)', 'Curva 8', 'Curva 9 (puerto deportivo)', 'Curva 10', 'Curva 11', 'Curva 12', 'Curva 13', 'Curva 14', 'Curva 15', 'Curva 16'])  # type: ignore[attr-defined]
    return pista


REGISTRO_PISTAS: dict = {
    'singapur': {
        "nombre": 'Marina Bay',
        "pais": 'Singapur',
        "longitud_real_m": 4940,
        "curvas": 19,
        "vueltas": 62,
        "constructor": pista_singapur,
    },
    'estados-unidos': {
        "nombre": 'Circuit of the Americas',
        "pais": 'Estados Unidos',
        "longitud_real_m": 5513,
        "curvas": 20,
        "vueltas": 56,
        "constructor": pista_estados_unidos,
    },
    'mexico': {
        "nombre": 'Autódromo Hermanos Rodríguez',
        "pais": 'México',
        "longitud_real_m": 4304,
        "curvas": 17,
        "vueltas": 71,
        "constructor": pista_mexico,
    },
    'brasil': {
        "nombre": 'Autódromo José Carlos Pace (Interlagos)',
        "pais": 'Brasil',
        "longitud_real_m": 4309,
        "curvas": 15,
        "vueltas": 71,
        "constructor": pista_brasil,
    },
    'las-vegas': {
        "nombre": 'Las Vegas Strip Circuit',
        "pais": 'Estados Unidos',
        "longitud_real_m": 6201,
        "curvas": 17,
        "vueltas": 50,
        "constructor": pista_las_vegas,
    },
    'catar': {
        "nombre": 'Lusail International Circuit',
        "pais": 'Catar',
        "longitud_real_m": 5419,
        "curvas": 16,
        "vueltas": 57,
        "constructor": pista_catar,
    },
    'abu-dabi': {
        "nombre": 'Yas Marina Circuit',
        "pais": 'Emiratos Árabes Unidos',
        "longitud_real_m": 5281,
        "curvas": 16,
        "vueltas": 58,
        "constructor": pista_abu_dabi,
    },
}
"""Registro de las pistas del grupo C por clave (nombre, país, longitud real en m,
número de curvas, vueltas de carrera real y constructor)."""
