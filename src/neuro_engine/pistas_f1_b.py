"""Ocho circuitos de Formula 1 para neuro-engine (lote B).

Replica EXACTAMENTE la convencion de :func:`pista_monaco` en
:mod:`neuro_engine.pista`: aproximacion a escala 0.17816 (la misma que
Monaco: 594.51 m sim / 3337 m reales, ~1:5.6), construida a mano con arcos
circulares y rectas (:func:`_arco`, :func:`_recta`,
:func:`_anexar_tramo_arco`), continuidad de tangente C1 en todos los
empalmes, recorrido en sentido horario (con +Y hacia arriba), cierre exacto
resolviendo un sistema 2x2 para dos rectas de longitud libre, salida en
``(0, 0)`` y semiancho por defecto 5.0 m.

Son APROXIMACIONES, no trazo GPS: las rectas y los radios se redondean a
valores limpios y las separaciones entre tramos se exageran donde el
trazado real, a esta escala, quedaria mas estrecho que el propio ancho de
la pista (10 m con el semiancho por defecto). La longitud total de cada
pista se ajusta por escalado uniforme a ``longitud_real_m * ESCALA``.

Longitudes y numero de curvas verificados en la web (2026-11-30):
Red Bull Ring 4318 m / 10 curvas (FIA/Formula 1); Silverstone 5891 m /
18 (FIA); Spa-Francorchamps 7004 m / 19; Hungaroring 4381 m / 14;
Zandvoort 4259 m / 14; Monza 5793 m / 11; Madring 5474 m / 22 segun el
anuncio oficial (McLaren/F1; como construido se publica 5.414-5.416 km,
Wikipedia/racingcircuits.info — la diferencia es ~1 % y el modelo usa el
valor anunciado, 5474 m); Baku 6003 m / 20.

Vueltas reales de F1 (formato ~305 km, verificadas 2026-11-30 en el
calendario/resultados 2026): Austria 71, Gran Bretana 52, Belgica 44,
Hungria 70, Paises Bajos 72, Italia 53, Madrid 57 (CORRECCION al valor
de partida 56: el GP de Espana 2026 se corrio a 57 vueltas, 308.5 km),
Azerbaiyan 51. El formato corto de 10 vueltas para videos es la
constante global :data:`VUELTAS_CORTO`, no un campo por pista.

Notas de fidelidad del modelo:
- Baku corre en sentido ANTIHORARIO en la realidad; aqui se modela en
  sentido horario (espejo) como todas las demas, por coherencia con la
  convencion de Monaco y del motor.
- La seccion del castillo de Baku mide 7.6 m de ancho en la realidad,
  que a esta escala serian 1.35 m: imposible con el semiancho comun de
  5.0 m. Se conserva el ancho comun y solo se reproduce el trazado
  estrecho y revirado (radios de 12-13 m, rectas de 8-12 m).
- El peralte de Zandvoort (Tarzan, Hugenholtz, Arie Luyendijk) y de La
  Monumental del Madring (24 grados) no se modela: el motor es 2D y el
  peralte se aproxima con radios amplios (30 m en Arie Luyendijk, 45 m
  en La Monumental).
- La horquilla de La Source (Spa) es el unico giro de 180 grados del
  lote; el resto de horquillas quedan en 130-170 grados.

Cada constructor devuelve una :class:`Pista` con el atributo
``curvas_<clave>``: tupla de ``(nombre, s)`` con el nombre de cada curva
numerada y su posicion de inicio en longitud de arco ``s`` (metros), en
orden de recorrido; y el atributo ``cierre_m``: error de cierre de la
construccion (distancia entre el punto final construido y el origen
antes de limpiar duplicados; debe ser < 1e-6 m).
"""

import math

import numpy as np

from .pista import Pista, _TOL_CIERRE, _anexar_tramo_arco, _arco, _recta

ESCALA: float = 0.17816
"""Escala comun del lote: longitud_sim = longitud_real_m * ESCALA."""

VUELTAS_CORTO: int = 10
"""Vueltas del formato corto para videos (constante global, no por pista)."""

_SEPARACION_MINIMA_M: float = 10.8
"""Separacion minima exigida entre piernas con >60 m de arco entre si."""


def _cruces_propios(polilinea: np.ndarray) -> list[tuple[int, int]]:
    """Pares de segmentos no adyacentes que se cruzan propiamente.

    Misma definicion que ``_cruces_propios`` de ``tests/test_pista.py``:
    la polilinea se trata como circuito cerrado y solo cuentan los cruces
    propios (signos de orientacion opuestos en ambos lados).
    """
    n = len(polilinea)
    a = polilinea
    b = np.roll(polilinea, -1, axis=0)
    cruces: list[tuple[int, int]] = []
    for i in range(n):
        p1, p2 = a[i], b[i]
        d1 = (b[:, 0] - a[:, 0]) * (p1[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p1[0] - a[:, 0])
        d2 = (b[:, 0] - a[:, 0]) * (p2[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p2[0] - a[:, 0])
        d3 = (p2[0] - p1[0]) * (a[:, 1] - p1[1]) - (p2[1] - p1[1]) * (a[:, 0] - p1[0])
        d4 = (p2[0] - p1[0]) * (b[:, 1] - p1[1]) - (p2[1] - p1[1]) * (b[:, 0] - p1[0])
        candidatos = ((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))
        for k in np.nonzero(candidatos)[0]:
            k = int(k)
            if k <= i:
                continue
            if k in ((i - 1) % n, (i + 1) % n):
                continue
            if i == 0 and k == n - 1:
                continue
            cruces.append((i, k))
    return cruces


def _separacion_minima(pista: Pista, d_arco_min: float = 60.0) -> float:
    """Distancia minima entre vertices con mas de ``d_arco_min`` de arco.

    Distancia de arco circular (``min(d, L - d)``), como el test de
    separacion entre piernas de Monaco.
    """
    longitud = pista.longitud_total
    ac = pista.acumulado[:-1]
    d_arco = np.abs(ac[:, None] - ac[None, :])
    d_arco = np.minimum(d_arco, longitud - d_arco)
    dist = np.hypot(
        pista.centro[:, 0][:, None] - pista.centro[:, 0][None, :],
        pista.centro[:, 1][:, None] - pista.centro[:, 1][None, :],
    )
    mascara = d_arco > d_arco_min
    if not np.any(mascara):
        return float("inf")
    return float(np.min(dist[mascara]))


def _n_muestras_arco(barrido_deg: float) -> int:
    """~1 punto cada 5 grados de arco."""
    return max(4, int(abs(float(barrido_deg)) / 5.0) + 1)


def _n_muestras_recta(longitud: float) -> int:
    """~1 punto cada 4 m de recta."""
    return max(3, int(float(longitud) / 4.0) + 1)


def _simular_cierre(
    tramos: list[tuple[str, str, float | None, float | None, float | None]],
    libres: tuple[str, str],
    rumbo0: float,
    escala: float,
) -> dict[str, float] | None:
    """Simula con las rectas libres en longitud 0 y resuelve el cierre 2x2.

    Identico a la fase 1 de :func:`pista_monaco` (arcos con ``n=2``: solo
    importan sus extremos). Devuelve las longitudes resueltas o ``None``
    si el sistema es casi singular (``|det| < 0.2``).
    """
    x, y, rumbo = 0.0, 0.0, rumbo0
    rumbos_libres: dict[str, float] = {}
    for nombre, kind, radio, barrido, longitud in tramos:
        if kind == "recta":
            if nombre in libres:
                rumbos_libres[nombre] = rumbo
            elif longitud is not None:
                # Recta libre no elegida en este par: longitud 0.
                longitud_m = float(longitud) * escala
                x += longitud_m * math.cos(rumbo)
                y += longitud_m * math.sin(rumbo)
        else:
            assert radio is not None and barrido is not None
            _, x, y, rumbo = _anexar_tramo_arco(
                x, y, rumbo, float(radio) * escala, float(barrido), 2
            )
    matriz = np.array(
        [
            [math.cos(rumbos_libres[libres[0]]), math.cos(rumbos_libres[libres[1]])],
            [math.sin(rumbos_libres[libres[0]]), math.sin(rumbos_libres[libres[1]])],
        ],
        dtype=np.float64,
    )
    if abs(float(np.linalg.det(matriz))) < 0.2:
        return None
    solucion = np.linalg.solve(matriz, np.array([-x, -y], dtype=np.float64))
    return {libres[0]: float(solucion[0]), libres[1]: float(solucion[1])}


def _construir_muestreado(
    tramos: list[tuple[str, str, float | None, float | None, float | None]],
    longitudes_libres: dict[str, float],
    rumbo0: float,
    escala: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Construye la polilinea muestreada con las longitudes libres dadas.

    Identico a la fase 2 de :func:`pista_monaco`: cada tramo comparte su
    primer punto con el final del anterior.
    """
    tramos_pts: list[np.ndarray] = []
    x, y, rumbo = 0.0, 0.0, rumbo0
    for nombre, kind, radio, barrido, longitud in tramos:
        if kind == "recta":
            if nombre in longitudes_libres:
                longitud_m = longitudes_libres[nombre]
            elif longitud is not None:
                longitud_m = float(longitud) * escala
            else:
                # Recta libre no elegida: longitud 0 (puntos duplicados,
                # eliminados por Pista).
                longitud_m = 0.0
            x_fin = x + longitud_m * math.cos(rumbo)
            y_fin = y + longitud_m * math.sin(rumbo)
            tramos_pts.append(_recta((x, y), (x_fin, y_fin), _n_muestras_recta(longitud_m)))
            x, y = x_fin, y_fin
        else:
            assert radio is not None and barrido is not None
            pts, x, y, rumbo = _anexar_tramo_arco(
                x, y, rumbo, float(radio) * escala, float(barrido),
                _n_muestras_arco(float(barrido)),
            )
            tramos_pts.append(pts)
    polilinea = np.vstack(tramos_pts)
    if math.hypot(
        float(polilinea[-1, 0] - polilinea[0, 0]),
        float(polilinea[-1, 1] - polilinea[0, 1]),
    ) > _TOL_CIERRE:
        polilinea = np.vstack((polilinea, polilinea[0:1]))
    return polilinea, tramos_pts


def _construir_pista(
    *,
    tramos: list[tuple[str, str, float | None, float | None, float | None]],
    pares_libres: list[tuple[str, str]],
    rumbo0_deg: float,
    longitud_objetivo_m: float,
    hitos: list[str],
    inicio_nombre: dict[str, str],
    atributo_curvas: str,
    semiancho: float = 5.0,
) -> Pista:
    """Constructor generico del lote B (misma tecnica que pista_monaco).

    Args:
        tramos: Tabla en orden de recorrido: ``(nombre, kind, radio,
            barrido_deg, longitud)``; ``kind`` es ``"recta"`` (longitud
            fija en metros, ``None`` si es libre) o ``"arco"`` (radio en
            metros y barrido en grados; negativo = derecha).
        pares_libres: Pares candidatos de rectas libres, en orden de
            preferencia; se toma el primero que cierre con longitudes
            positivas, sin autointersecciones y con separacion minima.
        rumbo0_deg: Rumbo inicial en grados (0 = este).
        longitud_objetivo_m: Longitud sim objetivo (real * ESCALA); se
            alcanza por escalado uniforme iterativo.
        hitos: Nombres de las curvas en orden de recorrido.
        inicio_nombre: Hito -> nombre del tramo donde empieza.
        atributo_curvas: Nombre del atributo ``curvas_<clave>`` a fijar.
        semiancho: Semiancho de la pista (por defecto 5.0 m).

    Returns:
        Pista cerrada con ``curvas_<clave>`` y ``cierre_m``.

    Raises:
        ValueError: Si la suma de barridos no es -360 grados, si ningun
            par libre cierra valido o si la validacion final falla.
    """
    suma_barridos = sum(
        float(barrido) for _, kind, _, barrido, _ in tramos if kind == "arco"
    )
    if abs(suma_barridos + 360.0) > 1e-9:
        raise ValueError(
            f"La suma de barridos debe ser -360 grados, recibida {suma_barridos:.3f}."
        )
    rumbo0 = math.radians(rumbo0_deg)

    # Fase A: elegir el par de rectas libres. Se prueban primero los
    # pares preferidos y despues todos los pares de rectas de la tabla;
    # de los que cierran valido (longitudes positivas y moderadas, sin
    # autointersecciones y con separacion minima) se toma el de menor
    # distorsion respecto a las longitudes nominales de diseno.
    nombres_rectas = [
        nombre for nombre, kind, _, _, _ in tramos if kind == "recta"
    ]
    nominal = {
        nombre: float(longitud)
        for nombre, kind, _, _, longitud in tramos
        if kind == "recta"
    }
    candidatos: list[tuple[str, str]] = []
    for par in pares_libres:
        if par not in candidatos and (par[1], par[0]) not in candidatos:
            candidatos.append(par)
    for i, a in enumerate(nombres_rectas):
        for b in nombres_rectas[i + 1:]:
            if (a, b) not in candidatos and (b, a) not in candidatos:
                candidatos.append((a, b))
    mejor: tuple[float, tuple[str, str]] | None = None
    diagnostico: list[str] = []
    for par in candidatos:
        libres = _simular_cierre(tramos, par, rumbo0, 1.0)
        if libres is None:
            diagnostico.append(f"{par}: sistema casi singular")
            continue
        if any(valor <= 0.0 for valor in libres.values()):
            diagnostico.append(f"{par}: longitud no positiva {libres}")
            continue
        if any(valor > 0.45 * longitud_objetivo_m for valor in libres.values()):
            diagnostico.append(f"{par}: libre demasiado larga {libres}")
            continue
        polilinea, _ = _construir_muestreado(tramos, libres, rumbo0, 1.0)
        # OJO: el cruce se comprueba sobre el centro LIMPIO (Pista
        # elimina los puntos duplicados de los empalmes); sobre la
        # polilinea cruda los dos segmentos a ambos lados de un empalme
        # comparten vertice y el test de orientacion da falsos positivos.
        pista_prueba = Pista(polilinea, semiancho=semiancho)
        cruces = _cruces_propios(pista_prueba.centro)
        if cruces:
            diagnostico.append(f"{par}: {len(cruces)} cruces {libres}")
            continue
        separacion = _separacion_minima(pista_prueba)
        if separacion < _SEPARACION_MINIMA_M:
            diagnostico.append(f"{par}: separacion {separacion:.2f} m")
            continue
        coste = abs(libres[par[0]] - nominal[par[0]]) + abs(
            libres[par[1]] - nominal[par[1]]
        )
        if mejor is None or coste < mejor[0]:
            mejor = (coste, par)
    if mejor is None:
        raise ValueError(
            "Ningun par de rectas libres cierra valido: "
            + "; ".join(diagnostico)
        )
    par_elegido = mejor[1]

    # Fase B: escalado uniforme iterativo hasta la longitud objetivo.
    escala = 1.0
    polilinea = np.zeros((2, 2), dtype=np.float64)
    tramos_pts: list[np.ndarray] = []
    libres = {}
    for _ in range(3):
        libres = _simular_cierre(tramos, par_elegido, rumbo0, escala)
        assert libres is not None
        polilinea, tramos_pts = _construir_muestreado(tramos, libres, rumbo0, escala)
        pista = Pista(polilinea, semiancho=semiancho)
        escala *= longitud_objetivo_m / pista.longitud_total
    libres = _simular_cierre(tramos, par_elegido, rumbo0, escala)
    assert libres is not None
    polilinea, tramos_pts = _construir_muestreado(tramos, libres, rumbo0, escala)
    cierre_m = float(
        math.hypot(
            float(polilinea[-1, 0] - polilinea[0, 0]),
            float(polilinea[-1, 1] - polilinea[0, 1]),
        )
    )
    if cierre_m > _TOL_CIERRE:
        raise ValueError(f"El cierre quedo en {cierre_m:.3g} m (> 1e-6 m).")
    pista = Pista(polilinea, semiancho=semiancho)
    if _cruces_propios(pista.centro):
        raise ValueError("La polilinea final tiene autointersecciones.")
    if _separacion_minima(pista) < _SEPARACION_MINIMA_M:
        raise ValueError(
            f"Separacion final {_separacion_minima(pista):.2f} m < {_SEPARACION_MINIMA_M} m."
        )
    pista.cierre_m = cierre_m  # type: ignore[attr-defined]

    # Hitos de curvas: misma contabilidad de vertices que pista_monaco
    # (cada tramo comparte su primer punto con el final del anterior).
    indice_por_tramo: dict[str, int] = {}
    mantenidos = 0
    for k, (nombre, _, _, _, _) in enumerate(tramos):
        if k == 0:
            indice_por_tramo[nombre] = 0
        else:
            indice_por_tramo[nombre] = mantenidos - 1
        mantenidos += len(tramos_pts[k]) - (1 if k > 0 else 0)
    hitos_s: list[tuple[str, float]] = []
    for nombre_hito in hitos:
        idx = indice_por_tramo[inicio_nombre[nombre_hito]]
        hitos_s.append((nombre_hito, float(pista.acumulado[idx])))
    setattr(pista, atributo_curvas, tuple(hitos_s))
    return pista


def pista_austria(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Red Bull Ring (Spielberg, Austria).

    Trazado real de 4318 m y 10 curvas (7 a la derecha, 3 a la izquierda),
    el de menos curvas del calendario; longitud sim ~769.3 m. Recta
    principal larga, subida a la horquilla Remus (T3) y descenso por
    Schlossgold (T4) hasta la T10 de vuelta a la recta. La suma de
    barridos es -360 grados; el cierre 2x2 lo resuelve el constructor
    generico con el par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 80.0),
        ("Niki Lauda", "arco", 14.0, -70.0, None),
        ("Aproximación a T2", "recta", None, None, 20.0),
        ("Curva 2", "arco", 40.0, 20.0, None),
        ("Aproximación a Remus", "recta", None, None, 50.0),
        ("Remus", "arco", 13.0, -130.0, None),
        ("Recta Remus–Schlossgold", "recta", None, None, 150.0),
        ("Schlossgold", "arco", 18.0, -55.0, None),
        ("Aproximación a T5", "recta", None, None, 40.0),
        ("Curva 5", "arco", 22.0, -30.0, None),
        ("Aproximación a T6", "recta", None, None, 30.0),
        ("Curva 6", "arco", 20.0, 40.0, None),
        ("Aproximación a T7", "recta", None, None, 25.0),
        ("Curva 7", "arco", 16.0, -60.0, None),
        ("Aproximación a T8", "recta", None, None, 30.0),
        ("Curva 8", "arco", 18.0, -45.0, None),
        ("Recta T8–T9", "recta", None, None, 120.0),
        ("Curva 9", "arco", 25.0, -15.0, None),
        ("Aproximación a T10", "recta", None, None, 20.0),
        ("Curva 10", "arco", 20.0, -15.0, None),
    ]
    hitos = [
        "Niki Lauda", "Curva 2", "Remus", "Schlossgold", "Curva 5",
        "Curva 6", "Curva 7", "Curva 8", "Curva 9", "Curva 10",
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Recta Remus–Schlossgold", "Recta T8–T9"),
            ("Aproximación a T5", "Recta T8–T9"),
            ("Recta Remus–Schlossgold", "Aproximación a T7"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=4318 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_austria",
    )


def pista_gran_bretana(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala de Silverstone (Gran Bretana).

    Trazado real de 5891 m y 18 curvas; longitud sim ~1049.5 m. Seccion
    lenta del Arena (Abbey, Village, The Loop, Aintree, Brooklands,
    Luffield), Wellington, la secuencia rapida Copse y
    Maggotts-Becketts-Chapel, Hangar, Stowe, Vale y Club de vuelta a la
    recta Hamilton. Maggotts, Becketts y Club se desdoblan en dos curvas
    numeradas cada uno, como en la numeracion oficial (T10-T11, T12-T13
    y T17-T18). El cierre 2x2 lo resuelve el constructor generico con
    el par de rectas libres de menor distorsion.
    El bucle del Arena (Loop/Aintree/Brooklands) se suaviza
    (+110/+40/+80 en vez de +140/+60/+110) y Luffield pasa
    de -170 a -130: con el trazado cerrado el bucle se solapaba
    con la entrada a Copse/Maggotts (4 autointersecciones) y
    ningun par de rectas libres cerraba sin cruces.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 80.0),
        ("Abbey", "arco", 30.0, -60.0, None),
        ("Aproximación a Farm", "recta", None, None, 11.6),
        ("Farm", "arco", 35.0, 40.0, None),
        ("Aproximación a Village", "recta", None, None, 10.0),
        ("Village", "arco", 16.0, -100.0, None),
        ("Aproximación a The Loop", "recta", None, None, 15.6),
        ("The Loop", "arco", 14.0, 110.0, None),
        ("Aproximación a Aintree", "recta", None, None, 17.0),
        ("Aintree", "arco", 20.0, 40.0, None),
        ("Aproximación a Brooklands", "recta", None, None, 8.0),
        ("Brooklands", "arco", 16.0, 80.0, None),
        ("Wellington", "recta", None, None, 104.7),
        ("Luffield", "arco", 14.0, -130.0, None),
        ("Aproximación a Woodcote", "recta", None, None, 30.6),
        ("Woodcote", "arco", 30.0, -30.0, None),
        ("Aproximación a Copse", "recta", None, None, 10.7),
        ("Copse", "arco", 30.0, -55.0, None),
        ("Aproximación a Maggotts", "recta", None, None, 15.0),
        ("Maggotts (primera)", "arco", 40.0, 25.0, None),
        ("Entre Maggotts", "recta", None, None, 13.4),
        ("Maggotts (segunda)", "arco", 35.0, -45.0, None),
        ("Entre Maggotts y Becketts", "recta", None, None, 15.7),
        ("Becketts (primera)", "arco", 30.0, 50.0, None),
        ("Entre Becketts", "recta", None, None, 13.0),
        ("Becketts (segunda)", "arco", 25.0, -85.0, None),
        ("Entre Becketts y Chapel", "recta", None, None, 15.3),
        ("Chapel", "arco", 40.0, 25.0, None),
        ("Hangar", "recta", None, None, 15.8),
        ("Stowe", "arco", 20.0, -110.0, None),
        ("Aproximación a Vale", "recta", None, None, 150.0),
        ("Vale", "arco", 18.0, 70.0, None),
        ("Aproximación a Club", "recta", None, None, 45.8),
        ("Club (primera)", "arco", 16.0, -95.0, None),
        ("Entre Club", "recta", None, None, 10.2),
        ("Club (segunda)", "arco", 20.0, -90.0, None),
    ]
    hitos = [
        "Abbey", "Farm", "Village", "The Loop", "Aintree", "Brooklands",
        "Luffield", "Woodcote", "Copse", "Maggotts (primera)",
        "Maggotts (segunda)", "Becketts (primera)", "Becketts (segunda)",
        "Chapel", "Stowe", "Vale", "Club (primera)", "Club (segunda)",
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Wellington", "Aproximación a Vale"),
            ("Aproximación a The Loop", "Hangar"),
            ("Aproximación a Village", "Aproximación a Club"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=5891 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_gran_bretana",
    )


def pista_belgica(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala de Spa-Francorchamps (Belgica).

    Trazado real de 7004 m y 19 curvas, el mas largo del calendario;
    longitud sim ~1247.8 m. Horquilla de La Source, bajada a Eau
    Rouge-Raidillon, recta de Kemmel (la mas larga del circuito),
    Les Combes, Malmedy, Bruxelles, Pouhon (doble vertice), Fagnes,
    Campus, Stavelot, Paul Frere, Blanchimont y la chicane de Bus Stop.
    Forma triangular: el cierre 2x2 lo resuelve el constructor
    generico con el par de rectas libres de menor distorsion.
    El retorno Stavelot-linea baja en ESE (Paul Frere -70 grados)
    en vez de mantenerse en E: con el trazado inicial el camino
    terminaba 275 m al norte del origen y el cierre exigia
    estirar la aproximacion a Blanchimont hasta 349 m. Para
    cuadrar la suma de barridos en -360, Blanchimont queda en
    +60 grados (kink exagerado frente a los ~30-40 reales) y
    Campus gira mas a la derecha (+10/-67).
    en vez de mantenerse en E: con el trazado inicial el camino
    terminaba 275 m al norte del origen y el cierre exigia
    estirar la aproximacion a Blanchimont hasta 349 m.
    generico con el par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 110.2),
        ("La Source", "arco", 12.0, -180.0, None),
        ("Bajada a Eau Rouge", "recta", None, None, 18.8),
        ("Eau Rouge", "arco", 45.0, 37.0, None),
        ("Entre Eau Rouge y Raidillon", "recta", None, None, 8.0),
        ("Raidillon (derecha)", "arco", 30.0, -35.0, None),
        ("Entre Raidillon", "recta", None, None, 8.0),
        ("Raidillon (izquierda)", "arco", 30.0, 35.0, None),
        ("Kemmel", "recta", None, None, 129.2),
        ("Les Combes (derecha)", "arco", 16.0, -55.0, None),
        ("Entre Les Combes", "recta", None, None, 8.9),
        ("Les Combes (izquierda)", "arco", 18.0, 65.0, None),
        ("Aproximación a Malmedy", "recta", None, None, 32.3),
        ("Malmedy", "arco", 20.0, -60.0, None),
        ("Aproximación a Bruxelles", "recta", None, None, 18.0),
        ("Bruxelles", "arco", 13.0, -115.0, None),
        ("Aproximación a Ickx", "recta", None, None, 68.6),
        ("Jacky Ickx", "arco", 30.0, 30.0, None),
        ("Aproximación a Pouhon", "recta", None, None, 49.9),
        ("Pouhon (primera)", "arco", 20.0, 70.0, None),
        ("Entre Pouhon", "recta", None, None, 10.4),
        ("Pouhon (segunda)", "arco", 20.0, 60.0, None),
        ("Aproximación a Fagnes", "recta", None, None, 50.9),
        ("Fagnes", "arco", 25.0, -45.0, None),
        ("Aproximación a Campus", "recta", None, None, 18.0),
        ("Campus (izquierda)", "arco", 30.0, 10.0, None),
        ("Entre Campus", "recta", None, None, 9.0),
        ("Campus (derecha)", "arco", 28.0, -67.0, None),
        ("Aproximación a Stavelot", "recta", None, None, 18.6),
        ("Stavelot", "arco", 16.0, -95.0, None),
        ("Aproximación a Paul Frère", "recta", None, None, 123.6),
        ("Paul Frère", "arco", 25.0, -70.0, None),
        ("Aproximación a Blanchimont", "recta", None, None, 87.6),
        ("Blanchimont", "arco", 40.0, 60.0, None),
        ("Aproximación a Bus Stop", "recta", None, None, 32.6),
        ("Bus Stop (izquierda)", "arco", 14.0, 65.0, None),
        ("Entre Bus Stop", "recta", None, None, 8.7),
        ("Bus Stop (derecha)", "arco", 14.0, -70.0, None),
    ]
    hitos = [
        "La Source", "Eau Rouge", "Raidillon (derecha)",
        "Raidillon (izquierda)", "Les Combes (derecha)",
        "Les Combes (izquierda)", "Malmedy", "Bruxelles", "Jacky Ickx",
        "Pouhon (primera)", "Pouhon (segunda)", "Fagnes",
        "Campus (izquierda)", "Campus (derecha)", "Stavelot",
        "Paul Frère", "Blanchimont", "Bus Stop (izquierda)",
        "Bus Stop (derecha)",
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Kemmel", "Aproximación a Pouhon"),
            ("Aproximación a Malmedy", "Aproximación a Stavelot"),
            ("Aproximación a Bruxelles", "Entre Pouhon"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=7004 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_belgica",
    )


def pista_hungria(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Hungaroring (Hungria).

    Trazado real de 4381 m y 14 curvas, revirado y sin rectas largas;
    longitud sim ~780.5 m. Las curvas no tienen nombre oficial
    consolidado, asi que los hitos son ``Curva 1`` a ``Curva 14`` en
    orden de recorrido. El cierre 2x2 lo resuelve el constructor
    generico con el par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 50.0),
        ("Curva 1", "arco", 14.0, -95.0, None),
        ("Aproximación a T2", "recta", None, None, 15.0),
        ("Curva 2", "arco", 22.0, 30.0, None),
        ("Aproximación a T3", "recta", None, None, 20.0),
        ("Curva 3", "arco", 18.0, -85.0, None),
        ("Aproximación a T4", "recta", None, None, 20.0),
        ("Curva 4", "arco", 16.0, 60.0, None),
        ("Aproximación a T5", "recta", None, None, 25.0),
        ("Curva 5", "arco", 20.0, -70.0, None),
        ("Aproximación a T6", "recta", None, None, 20.0),
        ("Curva 6", "arco", 25.0, 40.0, None),
        ("Aproximación a T7", "recta", None, None, 15.0),
        ("Curva 7", "arco", 18.0, -80.0, None),
        ("Aproximación a T8", "recta", None, None, 20.0),
        ("Curva 8", "arco", 22.0, 35.0, None),
        ("Aproximación a T9", "recta", None, None, 15.0),
        ("Curva 9", "arco", 16.0, -90.0, None),
        ("Aproximación a T10", "recta", None, None, 20.0),
        ("Curva 10", "arco", 28.0, 25.0, None),
        ("Aproximación a T11", "recta", None, None, 25.0),
        ("Curva 11", "arco", 18.0, -95.0, None),
        ("Aproximación a T12", "recta", None, None, 20.0),
        ("Curva 12", "arco", 20.0, 40.0, None),
        ("Aproximación a T13", "recta", None, None, 15.0),
        ("Curva 13", "arco", 16.0, -95.0, None),
        ("Aproximación a T14", "recta", None, None, 20.0),
        ("Curva 14", "arco", 30.0, 20.0, None),
    ]
    hitos = [f"Curva {i}" for i in range(1, 15)]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Aproximación a T5", "Aproximación a T11"),
            ("Aproximación a T9", "Aproximación a T13"),
            ("Aproximación a T7", "Aproximación a T12"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=4381 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_hungria",
    )


def pista_paises_bajos(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Circuit Zandvoort (Paises Bajos).

    Trazado real de 4259 m y 14 curvas; longitud sim ~758.8 m. Horquilla
    de Tarzan (T1), Gerlach, Hugenholtz (peraltada) y la rapida Arie
    Luyendijk (T13, peraltada) de vuelta a la recta. El peralte no se
    modela en 2D: se aproxima con radios amplios (18 m en Hugenholtz,
    30 m en Arie Luyendijk). El cierre 2x2 lo resuelve el constructor
    generico con el par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 45.0),
        ("Tarzan", "arco", 12.0, -160.0, None),
        ("Aproximación a Gerlach", "recta", None, None, 20.0),
        ("Gerlach", "arco", 20.0, -45.0, None),
        ("Aproximación a Hugenholtz", "recta", None, None, 15.0),
        ("Hugenholtz", "arco", 18.0, 60.0, None),
        ("Aproximación a T4", "recta", None, None, 20.0),
        ("Curva 4", "arco", 22.0, -35.0, None),
        ("Aproximación a T5", "recta", None, None, 25.0),
        ("Curva 5", "arco", 25.0, 40.0, None),
        ("Aproximación a T6", "recta", None, None, 20.0),
        ("Curva 6", "arco", 20.0, -45.0, None),
        ("Aproximación a T7", "recta", None, None, 15.0),
        ("Curva 7", "arco", 25.0, 35.0, None),
        ("Aproximación a T8", "recta", None, None, 20.0),
        ("Curva 8", "arco", 18.0, -50.0, None),
        ("Aproximación a T9", "recta", None, None, 15.0),
        ("Curva 9", "arco", 22.0, -40.0, None),
        ("Aproximación a T10", "recta", None, None, 20.0),
        ("Curva 10", "arco", 28.0, 30.0, None),
        ("Aproximación a T11", "recta", None, None, 15.0),
        ("Curva 11", "arco", 18.0, -50.0, None),
        ("Aproximación a T12", "recta", None, None, 25.0),
        ("Curva 12", "arco", 25.0, -30.0, None),
        ("Aproximación a Arie Luyendijk", "recta", None, None, 15.0),
        ("Arie Luyendijk", "arco", 30.0, -45.0, None),
        ("Aproximación a T14", "recta", None, None, 15.0),
        ("Curva 14", "arco", 22.0, -25.0, None),
    ]
    hitos = [
        "Tarzan", "Gerlach", "Hugenholtz", "Curva 4", "Curva 5",
        "Curva 6", "Curva 7", "Curva 8", "Curva 9", "Curva 10",
        "Curva 11", "Curva 12", "Arie Luyendijk", "Curva 14",
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Aproximación a T5", "Aproximación a T12"),
            ("Aproximación a Gerlach", "Aproximación a T11"),
            ("Aproximación a T6", "Aproximación a Arie Luyendijk"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=4259 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_paises_bajos",
    )


def pista_italia(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Autodromo Nazionale di Monza (Italia).

    Trazado real de 5793 m y 11 curvas; longitud sim ~1032.1 m. Recta
    principal larga, Variante del Rettifilo, Curva Grande, Variante
    della Roggia, las dos de Lesmo, la secuencia de Ascari y la
    Parabolica (giro largo de 165 grados, R = 25 m) de vuelta a la
    recta. El cierre 2x2 lo resuelve el constructor generico con el
    par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 110.0),
        ("Variante del Rettifilo (derecha)", "arco", 14.0, -70.0, None),
        ("Entre Rettifilo", "recta", None, None, 8.0),
        ("Variante del Rettifilo (izquierda)", "arco", 14.0, 65.0, None),
        ("Aproximación a Curva Grande", "recta", None, None, 60.0),
        ("Curva Grande", "arco", 35.0, -80.0, None),
        ("Aproximación a Roggia", "recta", None, None, 45.0),
        ("Variante della Roggia (izquierda)", "arco", 16.0, 70.0, None),
        ("Entre Roggia", "recta", None, None, 10.0),
        ("Variante della Roggia (derecha)", "arco", 16.0, -65.0, None),
        ("Aproximación a Lesmo 1", "recta", None, None, 45.0),
        ("Lesmo 1", "arco", 18.0, -85.0, None),
        ("Entre Lesmo", "recta", None, None, 12.0),
        ("Lesmo 2", "arco", 18.0, -75.0, None),
        ("Aproximación a Ascari", "recta", None, None, 55.0),
        ("Ascari (primera izquierda)", "arco", 20.0, 55.0, None),
        ("Entre Ascari", "recta", None, None, 10.0),
        ("Ascari (derecha)", "arco", 20.0, -60.0, None),
        ("Entre Ascari 2", "recta", None, None, 10.0),
        ("Ascari (segunda izquierda)", "arco", 20.0, 50.0, None),
        ("Aproximación a Parabolica", "recta", None, None, 50.0),
        ("Parabolica", "arco", 25.0, -165.0, None),
        ("Salida de Parabolica", "recta", None, None, 25.0),
    ]
    hitos = [
        "Variante del Rettifilo (derecha)",
        "Variante del Rettifilo (izquierda)",
        "Curva Grande",
        "Variante della Roggia (izquierda)",
        "Variante della Roggia (derecha)",
        "Lesmo 1", "Lesmo 2",
        "Ascari (primera izquierda)", "Ascari (derecha)",
        "Ascari (segunda izquierda)",
        "Parabolica",
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Recta principal", "Aproximación a Roggia"),
            ("Aproximación a Lesmo 1", "Aproximación a Ascari"),
            ("Aproximación a Parabolica", "Entre Lesmo"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=5793 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_italia",
    )


def pista_madrid(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Madring (Madrid, Espana).

    Circuito nuevo 2026, hibrido urbano-permanente alrededor de IFEMA:
    5474 m anunciados y 22 curvas (como construido se publica 5.414 m;
    vease el docstring del modulo). Longitud sim ~975.2 m. Sector
    urbano revirado (T5-T7), La Monumental (T12, peraltada ~24 grados,
    500 m de largo: aqui un arco largo de R = 45 m y 115 grados, sin
    peralte porque el motor es 2D), eses T16-T17 y regreso a la recta.
    57 vueltas en carrera (GP de Espana 2026, 308.5 km). El cierre 2x2
    lo resuelve el constructor generico con el par de rectas libres
    de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 60.0),
        ("Curva 1", "arco", 16.0, -70.0, None),
        ("Aproximación a T2", "recta", None, None, 15.0),
        ("Curva 2", "arco", 20.0, 50.0, None),
        ("Aproximación a T3", "recta", None, None, 15.0),
        ("Curva 3", "arco", 18.0, -60.0, None),
        ("Aproximación a T4", "recta", None, None, 15.0),
        ("Curva 4", "arco", 22.0, 45.0, None),
        ("Aproximación a T5", "recta", None, None, 15.0),
        ("Curva 5", "arco", 14.0, -80.0, None),
        ("Aproximación a T6", "recta", None, None, 15.0),
        ("Curva 6", "arco", 14.0, 70.0, None),
        ("Aproximación a T7", "recta", None, None, 15.0),
        ("Curva 7", "arco", 14.0, -75.0, None),
        ("Aproximación a T8", "recta", None, None, 15.0),
        ("Curva 8", "arco", 25.0, 40.0, None),
        ("Aproximación a T9", "recta", None, None, 15.0),
        ("Curva 9", "arco", 20.0, -55.0, None),
        ("Aproximación a T10", "recta", None, None, 15.0),
        ("Curva 10", "arco", 25.0, 35.0, None),
        ("Aproximación a T11", "recta", None, None, 25.0),
        ("Curva 11", "arco", 18.0, -65.0, None),
        ("Aproximación a La Monumental", "recta", None, None, 20.0),
        ("La Monumental", "arco", 45.0, -115.0, None),
        ("Aproximación a T13", "recta", None, None, 25.0),
        ("Curva 13", "arco", 22.0, 50.0, None),
        ("Aproximación a T14", "recta", None, None, 15.0),
        ("Curva 14", "arco", 20.0, -60.0, None),
        ("Aproximación a T15", "recta", None, None, 15.0),
        ("Curva 15", "arco", 25.0, 45.0, None),
        ("Aproximación a T16", "recta", None, None, 20.0),
        ("Curva 16", "arco", 22.0, -55.0, None),
        ("Aproximación a T17", "recta", None, None, 15.0),
        ("Curva 17", "arco", 22.0, 50.0, None),
        ("Aproximación a T18", "recta", None, None, 15.0),
        ("Curva 18", "arco", 18.0, -70.0, None),
        ("Aproximación a T19", "recta", None, None, 15.0),
        ("Curva 19", "arco", 25.0, 40.0, None),
        ("Aproximación a T20", "recta", None, None, 15.0),
        ("Curva 20", "arco", 20.0, -60.0, None),
        ("Aproximación a T21", "recta", None, None, 15.0),
        ("Curva 21", "arco", 25.0, 45.0, None),
        ("Aproximación a T22", "recta", None, None, 15.0),
        ("Curva 22", "arco", 18.0, -65.0, None),
    ]
    hitos = [f"Curva {i}" for i in range(1, 12)] + ["La Monumental"] + [
        f"Curva {i}" for i in range(13, 23)
    ]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Aproximación a T11", "Aproximación a T16"),
            ("Aproximación a T4", "Aproximación a T18"),
            ("Recta principal", "Aproximación a T13"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=5474 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_madrid",
    )


def pista_azerbaiyan(semiancho: float = 5.0) -> Pista:
    """Aproximacion a escala del Baku City Circuit (Azerbaiyan).

    Trazado real de 6003 m y 20 curvas; longitud sim ~1069.5 m. Recta
    principal larguisima (2.2 km reales, ~392 m sim), siete curvas de
    90 grados al inicio, seccion del castillo (T8-T12, la mas estrecha
    del calendario con 7.6 m reales) y regreso por la recta del mar.
    El circuito real corre en sentido ANTIHORARIO: aqui se modela en
    Las curvas de 90 grados del primer y del segundo sector se
    suavizan en el modelo (40-70 grados) para que el lazo cierre a
    esta escala sin estirar ninguna recta mas alla de lo razonable.
    sentido horario (espejo), por coherencia con la convencion de
    Monaco. El cierre 2x2 lo resuelve el constructor generico con el
    par de rectas libres de menor distorsion.
    """
    tramos: list[tuple[str, str, float | None, float | None, float | None]] = [
        ("Recta principal", "recta", None, None, 308.0),
        ("Curva 1", "arco", 16.0, -40.0, None),
        ("Aproximación a T2", "recta", None, None, 21.7),
        ("Curva 2", "arco", 16.0, -50.0, None),
        ("Aproximación a T3", "recta", None, None, 28.4),
        ("Curva 3", "arco", 16.0, -40.0, None),
        ("Aproximación a T4", "recta", None, None, 51.6),
        ("Curva 4", "arco", 18.0, -40.0, None),
        ("Aproximación a T5", "recta", None, None, 27.0),
        ("Curva 5", "arco", 25.0, 40.0, None),
        ("Aproximación a T6", "recta", None, None, 16.6),
        ("Curva 6", "arco", 18.0, -30.0, None),
        ("Aproximación a T7", "recta", None, None, 18.4),
        ("Curva 7", "arco", 14.0, -40.0, None),
        ("Aproximación al Castillo", "recta", None, None, 15.3),
        ("Castillo (T8)", "arco", 12.0, 60.0, None),
        ("Entre Castillo 8–9", "recta", None, None, 8.6),
        ("Castillo (T9)", "arco", 12.0, -40.0, None),
        ("Entre Castillo 9–10", "recta", None, None, 9.3),
        ("Castillo (T10)", "arco", 12.0, 50.0, None),
        ("Entre Castillo 10–11", "recta", None, None, 10.7),
        ("Castillo (T11)", "arco", 13.0, -35.0, None),
        ("Entre Castillo 11–12", "recta", None, None, 14.3),
        ("Castillo (T12)", "arco", 13.0, 45.0, None),
        ("Aproximación a T13", "recta", None, None, 16.1),
        ("Curva 13", "arco", 20.0, -70.0, None),
        ("Aproximación a T14", "recta", None, None, 38.4),
        ("Curva 14", "arco", 25.0, 20.0, None),
        ("Aproximación a T15", "recta", None, None, 27.0),
        ("Curva 15", "arco", 18.0, -70.0, None),
        ("Aproximación a T16", "recta", None, None, 29.8),
        ("Curva 16", "arco", 22.0, 25.0, None),
        ("Aproximación a T17", "recta", None, None, 52.0),
        ("Curva 17", "arco", 18.0, -65.0, None),
        ("Aproximación a T18", "recta", None, None, 70.9),
        ("Curva 18", "arco", 20.0, -60.0, None),
        ("Aproximación a T19", "recta", None, None, 21.7),
        ("Curva 19", "arco", 25.0, 25.0, None),
        ("Aproximación a T20", "recta", None, None, 17.4),
        ("Curva 20", "arco", 18.0, -45.0, None),
    ]
    hitos = [f"Curva {i}" for i in range(1, 8)] + [
        f"Castillo (T{i})" for i in range(8, 13)
    ] + [f"Curva {i}" for i in range(13, 21)]
    return _construir_pista(
        semiancho=semiancho,
        tramos=tramos,
        pares_libres=[
            ("Aproximación a T4", "Aproximación a T18"),
            ("Aproximación a T3", "Aproximación a T13"),
            ("Aproximación al Castillo", "Aproximación a T15"),
        ],
        rumbo0_deg=0.0,
        longitud_objetivo_m=6003 * ESCALA,
        hitos=hitos,
        inicio_nombre={nombre: nombre for nombre in hitos},
        atributo_curvas="curvas_azerbaiyan",
    )


REGISTRO_PISTAS: dict[str, dict[str, object]] = {
    "austria": {
        "nombre": "Red Bull Ring",
        "pais": "Austria",
        "longitud_real_m": 4318,
        "curvas": 10,
        "vueltas": 71,
        "constructor": pista_austria,
    },
    "gran-bretana": {
        "nombre": "Silverstone",
        "pais": "Reino Unido",
        "longitud_real_m": 5891,
        "curvas": 18,
        "vueltas": 52,
        "constructor": pista_gran_bretana,
    },
    "belgica": {
        "nombre": "Circuit de Spa-Francorchamps",
        "pais": "Bélgica",
        "longitud_real_m": 7004,
        "curvas": 19,
        "vueltas": 44,
        "constructor": pista_belgica,
    },
    "hungria": {
        "nombre": "Hungaroring",
        "pais": "Hungría",
        "longitud_real_m": 4381,
        "curvas": 14,
        "vueltas": 70,
        "constructor": pista_hungria,
    },
    "paises-bajos": {
        "nombre": "Circuit Zandvoort",
        "pais": "Países Bajos",
        "longitud_real_m": 4259,
        "curvas": 14,
        "vueltas": 72,
        "constructor": pista_paises_bajos,
    },
    "italia": {
        "nombre": "Autodromo Nazionale di Monza",
        "pais": "Italia",
        "longitud_real_m": 5793,
        "curvas": 11,
        "vueltas": 53,
        "constructor": pista_italia,
    },
    "madrid": {
        "nombre": "Madring",
        "pais": "España",
        "longitud_real_m": 5474,
        "curvas": 22,
        "vueltas": 57,
        "constructor": pista_madrid,
    },
    "azerbaiyan": {
        "nombre": "Baku City Circuit",
        "pais": "Azerbaiyán",
        "longitud_real_m": 6003,
        "curvas": 20,
        "vueltas": 51,
        "constructor": pista_azerbaiyan,
    },
}
