"""Definición de circuitos cerrados por polilínea central y semiancho."""

import csv
import json
import math
from pathlib import Path
import numpy as np
from numba import njit

try:
    from .rayos import segmentos_desde_polilinea
except ImportError:
    from ..rayos import segmentos_desde_polilinea

# El alcance de los rayos sensores es R_max = R_MAX_FACTOR * ancho de pista
# = 3.5 * 2 * semiancho.
R_MAX_FACTOR: float = 3.5

_TOL_DUPLICADO: float = 1e-9
_TOL_NORMAL: float = 1e-12
_TOL_CIERRE: float = 1e-6


@njit(cache=True)
def proyectar_jit(
    px: float,
    py: float,
    centro: np.ndarray,
    acumulado: np.ndarray,
) -> tuple[float, float, int]:
    """Proyecta un punto 2D sobre la polilínea cerrada de la pista.

    Recorre todos los segmentos cerrados (incluido el segmento que une el
    último vértice con el primero), calcula la distancia al cuadrado y el
    parámetro de proyección en ``[0, 1]``, y devuelve los datos del segmento
    más cercano.

    Args:
        px: Coordenada X del punto a proyectar.
        py: Coordenada Y del punto a proyectar.
        centro: Arreglo ``float64`` de forma ``(n, 2)`` con los vértices de la
            línea central (debe tener ``n >= 2``, validado en Python).
        acumulado: Arreglo ``float64`` de forma ``(n + 1,)`` con la longitud de
            arco acumulada por vértice (``acumulado[0] = 0``,
            ``acumulado[n] = longitud_total``).

    Returns:
        Tupla ``(s, lateral, idx)`` donde ``s`` es la longitud de arco del
        punto proyectado en ``[0, L]``, ``lateral`` es la distancia con signo
        (positiva a la izquierda de la dirección de avance del segmento) e
        ``idx`` es el índice entero del segmento más cercano.
    """
    n = centro.shape[0]
    mejor_dist_sq = np.inf
    mejor_idx = 0
    mejor_t = 0.0
    mejor_cross = 0.0

    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        x1 = centro[i, 0]
        y1 = centro[i, 1]
        vx = centro[j, 0] - x1
        vy = centro[j, 1] - y1
        len_sq = vx * vx + vy * vy

        wx = px - x1
        wy = py - y1
        if len_sq > 0.0:
            t = (wx * vx + wy * vy) / len_sq
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        else:
            t = 0.0

        dx = px - (x1 + t * vx)
        dy = py - (y1 + t * vy)
        dist_sq = dx * dx + dy * dy

        if dist_sq < mejor_dist_sq:
            mejor_dist_sq = dist_sq
            mejor_idx = i
            mejor_t = t
            mejor_cross = vx * wy - vy * wx

    seg_len = acumulado[mejor_idx + 1] - acumulado[mejor_idx]
    s = acumulado[mejor_idx] + mejor_t * seg_len
    dist = math.sqrt(mejor_dist_sq)
    if dist == 0.0:
        lateral = 0.0
    elif mejor_cross >= 0.0:
        lateral = dist
    else:
        lateral = -dist

    return s, lateral, mejor_idx


@njit(cache=True)
def punto_en_jit(
    s: float,
    centro: np.ndarray,
    acumulado: np.ndarray,
) -> tuple[float, float, float]:
    """Obtiene posición y ángulo tangente de la polilínea a longitud de arco ``s``.

    La coordenada ``s`` se envuelve automáticamente módulo la longitud total
    ``L = acumulado[n]``. La tangente corresponde al ángulo del segmento que
    contiene a ``s``.

    Args:
        s: Longitud de arco deseada en metros.
        centro: Arreglo ``float64`` de forma ``(n, 2)`` con los vértices de la
            línea central (debe tener ``n >= 2``, validado en Python).
        acumulado: Arreglo ``float64`` de forma ``(n + 1,)`` con la longitud de
            arco acumulada por vértice.

    Returns:
        Tupla ``(x, y, angulo_tangente)`` con la posición interpolada y el
        ángulo tangente en radianes en ``[-pi, pi]``.
    """
    n = centro.shape[0]
    total = acumulado[n]
    s_mod = s % total
    if s_mod < 0.0 or s_mod >= total:
        s_mod = 0.0

    # Búsqueda binaria del segmento tal que acumulado[idx] <= s_mod < acumulado[idx + 1].
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if acumulado[mid] <= s_mod:
            lo = mid
        else:
            hi = mid - 1
    idx = lo

    j = idx + 1 if idx + 1 < n else 0
    x1 = centro[idx, 0]
    y1 = centro[idx, 1]
    vx = centro[j, 0] - x1
    vy = centro[j, 1] - y1

    seg_len = acumulado[idx + 1] - acumulado[idx]
    t = (s_mod - acumulado[idx]) / seg_len if seg_len > 0.0 else 0.0

    x = x1 + t * vx
    y = y1 + t * vy
    angulo = math.atan2(vy, vx)
    return x, y, angulo


class Pista:
    """Circuito cerrado definido por una polilínea central y su semiancho."""

    def __init__(
        self,
        centro: np.ndarray | list[list[float]] | list[tuple[float, float]],
        semiancho: float = 6.0,
    ) -> None:
        """Inicializa la pista validando geometría y precalculando longitudes,
        el giro máximo entre segmentos (``phi_max_giro``) y el margen SDF
        para sphere tracing (``sdf_margen``).

        Elimina vértices consecutivos duplicados (distancia menor que
        ``1e-9``), incluido un eventual punto de cierre idéntico al primero.

        Args:
            centro: Secuencia o arreglo de forma ``(n, 2)`` con las coordenadas
                ``(x, y)`` de la línea central (``n >= 8`` tras limpieza).
            semiancho: Mitad del ancho total de la pista en metros (``> 0``).

        Raises:
            ValueError: Si ``semiancho <= 0``, si ``centro`` no tiene forma
                ``(n, 2)`` o si quedan menos de 8 vértices válidos.
        """
        semiancho_f = float(semiancho)
        if not math.isfinite(semiancho_f) or semiancho_f <= 0.0:
            raise ValueError(
                f"El semiancho debe ser un número finito positivo, recibido {semiancho}."
            )

        pts = np.asarray(centro, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(
                f"Se esperaba un arreglo de forma (n, 2) para centro, recibido {pts.shape}."
            )
        if pts.shape[0] < 2:
            raise ValueError(
                "La polilínea central requiere al menos 2 vértices antes de "
                "la limpieza (se exigen al menos 8 vértices distintos tras "
                f"limpiar duplicados), recibidos {pts.shape[0]}."
            )

        # Eliminación de vértices consecutivos duplicados (distancia < 1e-9).
        limpios: list[np.ndarray] = [pts[0]]
        for i in range(1, pts.shape[0]):
            dx = float(pts[i, 0] - limpios[-1][0])
            dy = float(pts[i, 1] - limpios[-1][1])
            if math.hypot(dx, dy) >= _TOL_DUPLICADO:
                limpios.append(pts[i])

        # Si el último punto coincide con el primero, se omite para evitar un
        # segmento de cierre degenerado de longitud cero.
        while len(limpios) >= 2:
            dx = float(limpios[-1][0] - limpios[0][0])
            dy = float(limpios[-1][1] - limpios[0][1])
            if math.hypot(dx, dy) < _TOL_DUPLICADO:
                limpios.pop()
            else:
                break

        if len(limpios) < 8:
            raise ValueError(
                f"La pista requiere al menos 8 vértices distintos, quedaron {len(limpios)}."
            )

        self.centro: np.ndarray = np.ascontiguousarray(limpios, dtype=np.float64)
        self.semiancho: float = semiancho_f

        diffs = np.roll(self.centro, -1, axis=0) - self.centro
        longitudes = np.hypot(diffs[:, 0], diffs[:, 1])
        self.acumulado: np.ndarray = np.empty(self.centro.shape[0] + 1, dtype=np.float64)
        self.acumulado[0] = 0.0
        self.acumulado[1:] = np.cumsum(longitudes)
        self._longitud_total: float = float(self.acumulado[-1])

        # Margen SDF para sphere tracing (ver ``neuro_engine.rayos``): el
        # muro más cercano a la línea central está a distancia
        # ``semiancho * cos(phi_max / 2)`` (el desplazamiento por promedio
        # de normales de ``muros()`` estrecha el muro en los vértices), así
        # que ``sdf_margen - dist(p, centro)`` es una cota inferior segura
        # de la distancia de ``p`` a cualquier muro. Verificado en las 24
        # pistas F1 + defecto: ``min_muro_centro == sdf_margen`` (2026-11-30).
        tangentes = diffs / longitudes[:, np.newaxis]
        prev = np.roll(tangentes, 1, axis=0)
        cos_phi = np.clip(
            np.sum(prev * tangentes, axis=1), -1.0, 1.0
        )
        self.phi_max_giro: float = float(np.arccos(cos_phi).max())
        self.sdf_margen: float = float(
            semiancho_f * math.cos(self.phi_max_giro / 2.0)
        )

    @property
    def longitud_total(self) -> float:
        """Longitud total del circuito cerrado en metros."""
        return self._longitud_total

    def muros(self) -> np.ndarray:
        """Construye los segmentos de los muros izquierdo y derecho de la pista.

        Calcula la polilínea desplazada a distancia ``semiancho`` hacia la
        izquierda y hacia la derecha usando en cada vértice el promedio
        normalizado de las normales unitarias de los dos segmentos adyacentes.

        Nota geométrica:
            En un vértice con ángulo de giro ``phi``, el desplazamiento por
            promedio de normales deja la distancia perpendicular real al muro
            en ``semiancho * cos(phi / 2)``. Para la pista por defecto (giro
            máximo de ~6 grados por vértice), el estrechamiento es de ~0.14 %,
            despreciable; para polilíneas arbitrarias cargadas desde JSON/CSV
            con esquinas bruscas, el muro se acerca a la línea central y el
            borde exterior puede llegar a autointersectarse.

        Returns:
            Arreglo ``float64`` contiguo de forma ``(2 * n, 4)`` con columnas
            ``(x1, y1, x2, y2)`` concatenando los muros izquierdo y derecho.
        """
        diffs = np.roll(self.centro, -1, axis=0) - self.centro
        longs = np.hypot(diffs[:, 0], diffs[:, 1])
        tangentes = diffs / longs[:, np.newaxis]

        # Normal izquierda de cada segmento: (-ty, tx).
        normales_seg = np.column_stack((-tangentes[:, 1], tangentes[:, 0]))
        normales_prev = np.roll(normales_seg, 1, axis=0)

        normales_vert = 0.5 * (normales_prev + normales_seg)
        magnitudes = np.hypot(normales_vert[:, 0], normales_vert[:, 1])

        # Respaldo ante eventual inversión exacta de 180 grados en un vértice.
        degenerados = magnitudes < _TOL_NORMAL
        if np.any(degenerados):
            normales_vert[degenerados] = normales_seg[degenerados]
            magnitudes[degenerados] = 1.0

        normales_vert /= magnitudes[:, np.newaxis]

        borde_izq = self.centro + self.semiancho * normales_vert
        borde_der = self.centro - self.semiancho * normales_vert

        segs_izq = segmentos_desde_polilinea(borde_izq, cerrado=True)
        segs_der = segmentos_desde_polilinea(borde_der, cerrado=True)
        return np.ascontiguousarray(np.vstack((segs_izq, segs_der)), dtype=np.float64)

    def proyectar(self, px: float, py: float) -> tuple[float, float, int]:
        """Proyecta un punto sobre la línea central de la pista.

        Args:
            px: Coordenada X del punto.
            py: Coordenada Y del punto.

        Returns:
            Tupla ``(s, lateral, idx)`` con longitud de arco, desplazamiento
            lateral con signo (positivo a la izquierda) e índice del segmento.

        Raises:
            ValueError: Si la polilínea central tiene menos de 2 vértices.
        """
        if self.centro.shape[0] < 2:
            raise ValueError("La polilínea central debe tener al menos 2 vértices.")
        s, lateral, idx = proyectar_jit(
            float(px),
            float(py),
            self.centro,
            self.acumulado,
        )
        return float(s), float(lateral), int(idx)

    def punto_en(self, s: float) -> tuple[float, float, float]:
        """Devuelve posición y dirección tangente a longitud de arco ``s``.

        Args:
            s: Longitud de arco en metros (envuelta módulo ``longitud_total``).

        Returns:
            Tupla ``(x, y, angulo_tangente)`` con coordenadas y ángulo en radianes.

        Raises:
            ValueError: Si la polilínea central tiene menos de 2 vértices.
        """
        if self.centro.shape[0] < 2:
            raise ValueError("La polilínea central debe tener al menos 2 vértices.")
        x, y, ang = punto_en_jit(float(s), self.centro, self.acumulado)
        return float(x), float(y), float(ang)

    def fuera_de_pista(self, px: float, py: float) -> bool:
        """Indica si el punto ``(px, py)`` excede los límites de la pista.

        Args:
            px: Coordenada X del punto.
            py: Coordenada Y del punto.

        Returns:
            ``True`` si ``abs(lateral) > semiancho``, ``False`` en caso contrario.
        """
        _, lateral, _ = self.proyectar(px, py)
        return bool(abs(lateral) > self.semiancho)

    def guardar_json(self, ruta: str | Path) -> None:
        """Guarda la pista en formato JSON con claves ``centro`` y ``semiancho``.

        Args:
            ruta: Ruta del archivo JSON de destino.
        """
        destino = Path(ruta)
        destino.parent.mkdir(parents=True, exist_ok=True)
        datos = {
            "centro": self.centro.tolist(),
            "semiancho": float(self.semiancho),
        }
        with destino.open("w", encoding="utf-8") as archivo:
            json.dump(datos, archivo, indent=2)

    @classmethod
    def cargar_json(cls, ruta: str | Path) -> "Pista":
        """Carga una pista desde un archivo JSON.

        Acepta la clave ``"centro"`` y también el alias ``"centerline"``.

        Args:
            ruta: Ruta del archivo JSON de origen.

        Returns:
            Instancia de ``Pista`` reconstruida.

        Raises:
            ValueError: Si el JSON no contiene ``"centro"`` ni ``"centerline"``.
        """
        origen = Path(ruta)
        with origen.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)

        if "centro" in datos:
            centro = datos["centro"]
        elif "centerline" in datos:
            centro = datos["centerline"]
        else:
            raise ValueError(
                "El archivo JSON debe contener la clave 'centro' o 'centerline'."
            )

        semiancho = float(datos.get("semiancho", 6.0))
        return cls(centro, semiancho=semiancho)

    @classmethod
    def cargar_csv(cls, ruta: str | Path, semiancho: float = 6.0) -> "Pista":
        """Carga una pista desde un archivo CSV con columnas ``x,y``.

        Si la primera fila no vacía no es numérica, se interpreta como cabecera
        y se omite automáticamente.

        Args:
            ruta: Ruta del archivo CSV de origen.
            semiancho: Semiancho de la pista en metros.

        Returns:
            Instancia de ``Pista`` construida a partir de las coordenadas leídas.

        Raises:
            ValueError: Si alguna fila de datos no contiene al menos dos
                valores numéricos válidos.
        """
        origen = Path(ruta)
        puntos: list[list[float]] = []
        primera_fila = True

        with origen.open("r", encoding="utf-8", newline="") as archivo:
            lector = csv.reader(archivo)
            for fila in lector:
                if not fila or all(celda.strip() == "" for celda in fila):
                    continue
                if len(fila) < 2:
                    if primera_fila:
                        primera_fila = False
                        continue
                    raise ValueError(f"Fila CSV incompleta: {fila!r}.")
                try:
                    x = float(fila[0].strip())
                    y = float(fila[1].strip())
                except ValueError:
                    if primera_fila:
                        primera_fila = False
                        continue
                    raise ValueError(f"Fila CSV no numérica: {fila!r}.") from None
                primera_fila = False
                puntos.append([x, y])

        return cls(puntos, semiancho=semiancho)


def _arco(
    centro_x: float,
    centro_y: float,
    radio: float,
    ang_inicial_deg: float,
    ang_final_deg: float,
    n: int,
) -> np.ndarray:
    """Muestrea ``n`` puntos a lo largo de un arco circular.

    Args:
        centro_x: Coordenada X del centro del arco.
        centro_y: Coordenada Y del centro del arco.
        radio: Radio del arco en metros.
        ang_inicial_deg: Ángulo polar inicial en grados.
        ang_final_deg: Ángulo polar final en grados.
        n: Cantidad de puntos a muestrear (incluye ambos extremos).

    Returns:
        Arreglo ``float64`` de forma ``(n, 2)``.
    """
    angulos = np.deg2rad(np.linspace(ang_inicial_deg, ang_final_deg, int(n)))
    xs = centro_x + radio * np.cos(angulos)
    ys = centro_y + radio * np.sin(angulos)
    return np.column_stack((xs, ys))


def _recta(
    p0: tuple[float, float] | np.ndarray,
    p1: tuple[float, float] | np.ndarray,
    n: int,
) -> np.ndarray:
    """Muestrea ``n`` puntos equiespaciados sobre un segmento recto.

    Args:
        p0: Punto inicial ``(x0, y0)``.
        p1: Punto final ``(x1, y1)``.
        n: Cantidad de puntos a muestrear (incluye ambos extremos).

    Returns:
        Arreglo ``float64`` de forma ``(n, 2)``.
    """
    t = np.linspace(0.0, 1.0, int(n))
    xs = float(p0[0]) + t * (float(p1[0]) - float(p0[0]))
    ys = float(p0[1]) + t * (float(p1[1]) - float(p0[1]))
    return np.column_stack((xs, ys))


def _anexar_tramo_arco(
    x: float,
    y: float,
    rumbo_rad: float,
    radio: float,
    barrido_deg: float,
    n: int,
) -> tuple[np.ndarray, float, float, float]:
    """Calcula un arco tangente al estado actual y devuelve sus puntos y final.

    Un ``barrido_deg < 0`` gira a la derecha (sentido horario con +Y hacia
    arriba) y un ``barrido_deg > 0`` gira a la izquierda.

    Args:
        x: Coordenada X de inicio del arco.
        y: Coordenada Y de inicio del arco.
        rumbo_rad: Ángulo tangente de llegada en radianes.
        radio: Radio del arco en metros.
        barrido_deg: Cambio angular en grados (negativo = derecha, positivo = izquierda).
        n: Cantidad de muestras del arco.

    Returns:
        Tupla ``(puntos, x_fin, y_fin, rumbo_fin_rad)``.
    """
    if barrido_deg < 0.0:
        cx = x + radio * math.sin(rumbo_rad)
        cy = y - radio * math.cos(rumbo_rad)
    else:
        cx = x - radio * math.sin(rumbo_rad)
        cy = y + radio * math.cos(rumbo_rad)

    ang_ini_deg = math.degrees(math.atan2(y - cy, x - cx))
    ang_fin_deg = ang_ini_deg + barrido_deg
    pts = _arco(cx, cy, radio, ang_ini_deg, ang_fin_deg, n)
    rumbo_fin = rumbo_rad + math.radians(barrido_deg)
    return pts, float(pts[-1, 0]), float(pts[-1, 1]), rumbo_fin


def pista_por_defecto(semiancho: float = 6.0) -> Pista:
    """Construye la pista propia por defecto en dos actos con empalme exacto C1.

    Este circuito es un trazado **propio** diseñado específicamente para
    evaluar neuroevolución (no corresponde a ningún circuito real de F1).
    Se construye mediante el método geométrico exacto de **arcos circulares y
    rectas** (``_arco`` y ``_recta``) con continuidad de tangente C1 en todos
    los empalmes, recorrido en sentido horario (visto con ``+Y`` hacia arriba)
    y cierre exacto al origen ``(0, 0)``:

    1. **Acto 1 (alta velocidad)**: recta de salida de 60 m hacia el este,
       seguida de una curva rápida abierta a la derecha (radio 55 m, 70 grados)
       y una recta de 40 m.
    2. **Acto 2 (frenada y horquilla)**: horquilla cerrada a la derecha de
       radio 16 m y 180 grados que obliga a reducir velocidad por límite de
       adherencia lateral.
    3. **Retorno y cierre suave**: recta de salida de horquilla (~19.44 m),
       transición suave a la izquierda (radio 25 m, 70 grados) hacia la recta
       de regreso hacia el oeste (~65.15 m) y curva de cierre a la derecha
       (radio 25 m, 180 grados) que empalma exactamente con la recta de salida.

    Las longitudes de las rectas de retorno se resuelven analíticamente por
    sistema lineal 2x2 para garantizar cierre exacto (< 1e-12 m), ausencia de
    autointersecciones y una longitud total cercana a 411 m (~130 vértices).

    Args:
        semiancho: Semiancho de la pista en metros (por defecto ``6.0``).

    Returns:
        Instancia cerrada y válida de ``Pista``.
    """
    l_salida = 60.0
    r_rapida = 55.0
    ang_rapida = -70.0
    l_media = 40.0
    r_horquilla = 16.0
    ang_horquilla = -180.0
    r_transicion = 25.0
    ang_transicion = 70.0
    r_cierre = 25.0
    ang_cierre = -180.0

    # Resolución exacta de las longitudes de las dos rectas de retorno (l_salida_hp
    # a rumbo +110 deg y l_regreso a rumbo 180 deg) para cerrar exactamente en (0, 0).
    x0, y0, rumbo0 = l_salida, 0.0, 0.0
    _, x0, y0, rumbo0 = _anexar_tramo_arco(x0, y0, rumbo0, r_rapida, ang_rapida, 2)
    x0 += l_media * math.cos(rumbo0)
    y0 += l_media * math.sin(rumbo0)
    _, x0, y0, rumbo0 = _anexar_tramo_arco(x0, y0, rumbo0, r_horquilla, ang_horquilla, 2)
    rumbo_salida_hp = rumbo0
    _, x0, y0, rumbo0 = _anexar_tramo_arco(
        x0, y0, rumbo0, r_transicion, ang_transicion, 2
    )
    rumbo_regreso = rumbo0
    _, x0, y0, _ = _anexar_tramo_arco(x0, y0, rumbo0, r_cierre, ang_cierre, 2)

    matriz = np.array(
        [
            [math.cos(rumbo_salida_hp), math.cos(rumbo_regreso)],
            [math.sin(rumbo_salida_hp), math.sin(rumbo_regreso)],
        ],
        dtype=np.float64,
    )
    l_salida_hp, l_regreso = np.linalg.solve(matriz, np.array([-x0, -y0], dtype=np.float64))

    # Construcción secuencial de los tramos empalmando exactamente extremo a extremo.
    tramos: list[np.ndarray] = []
    x, y, rumbo = 0.0, 0.0, 0.0

    # 1. Recta de salida (60 m hacia el este).
    x_fin = x + l_salida * math.cos(rumbo)
    y_fin = y + l_salida * math.sin(rumbo)
    tramos.append(_recta((x, y), (x_fin, y_fin), 16))
    x, y = x_fin, y_fin

    # 2. Curva rápida abierta a la derecha (R = 55 m, 70°).
    pts, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, r_rapida, ang_rapida, 14)
    tramos.append(pts)

    # 3. Recta intermedia (40 m).
    x_fin = x + l_media * math.cos(rumbo)
    y_fin = y + l_media * math.sin(rumbo)
    tramos.append(_recta((x, y), (x_fin, y_fin), 11))
    x, y = x_fin, y_fin

    # 4. Horquilla cerrada a la derecha (R = 16 m, 180°).
    pts, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, r_horquilla, ang_horquilla, 31)
    tramos.append(pts)

    # 5. Recta de salida de la horquilla.
    x_fin = x + float(l_salida_hp) * math.cos(rumbo)
    y_fin = y + float(l_salida_hp) * math.sin(rumbo)
    tramos.append(_recta((x, y), (x_fin, y_fin), 6))
    x, y = x_fin, y_fin

    # 6. Curva suave de transición a la izquierda hacia el regreso (R = 25 m, 70°).
    pts, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, r_transicion, ang_transicion, 13)
    tramos.append(pts)

    # 7. Recta de regreso hacia el oeste.
    x_fin = x + float(l_regreso) * math.cos(rumbo)
    y_fin = y + float(l_regreso) * math.sin(rumbo)
    tramos.append(_recta((x, y), (x_fin, y_fin), 17))
    x, y = x_fin, y_fin

    # 8. Curva suave de cierre a la derecha (R = 25 m, 180°) hasta (0, 0).
    pts, x, y, rumbo = _anexar_tramo_arco(x, y, rumbo, r_cierre, ang_cierre, 31)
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
    return pista


def pista_monaco(semiancho: float = 5.0) -> Pista:
    """Construye una aproximación a escala ~1:5.5 del Circuit de Monaco.

    Es una **aproximación** al trazado real de 3,337 km (forma y secuencia
    de curvas a escala ~1:5.5), **no** el trazo GPS real: las rectas y los
    radios se redondean a valores limpios y las separaciones entre
    tramos se exageran donde el trazado real, a esta escala, quedaría
    más estrecho que el propio ancho de la pista (10 m con el semiancho
    por defecto). Se construye con la misma técnica que
    :func:`pista_por_defecto` — arcos circulares y rectas
    (:func:`_arco`, :func:`_recta`, :func:`_anexar_tramo_arco`) con
    continuidad de tangente C1 en todos los empalmes y cierre exacto
    resolviendo un sistema 2x2 para dos rectas de longitud libre.

    Recorrido en sentido horario (visto con ``+Y`` hacia arriba), salida
    en ``(0, 0)`` con rumbo 70 grados (nordeste, como la recta de
    boxes real), longitud total ~594.5 m (~326 vértices):

    1. **Recta principal** (51 m, rumbo 70°).
    2. **Sainte Dévote** (derecha, 85°, R = 14 m).
    3. **Subida al Casino / Beau Rivage** (recta de 16 m).
    4. **Casino: Massenet** (izquierda, 115°, R = 16 m) y **Casino**
       (derecha, 70°, R = 15 m).
    5. **Mirabeau** (derecha, 125°, R = 12 m).
    6. **Loews / Fairmont (horquilla)** (180°, R = 11 m) — véase la
       nota sobre su sentido más abajo.
    7. **Mirabeau Bas** (derecha, 115°, R = 12 m).
    8. **Portier** (doble derecha, 65° + 75°, R = 12 m).
    9. **Túnel** (recta de 87 m, la más larga del circuito).
    10. **Nouvelle Chicane** (izquierda 45° y derecha 50°, R = 14 m).
    11. **Tabac** (izquierda, 50°, R = 15 m).
    12. **Piscine** (izquierda 65° y derecha 45° en S, R = 18 m).
    13. **Rascasse** (derecha, 130°, R = 12 m).
    14. **Anthony Noghes** (derecha, 55°, R = 14 m) de vuelta a la
        recta principal.

    Nota sobre la horquilla — corrección al encargo:
        La horquilla de Loews/Fairmont es un giro a la **izquierda** de
        ~180° en el trazado real (tabla de giros medida por GPS y mapa
        oficial del circuito: ``Left, hairpin, 193°``), no a la derecha.
        Con la horquilla a la derecha el trazado no cierra con el túnel
        como recta larga y la forma deja de parecerse a Mónaco (el
        circuito degenera en un triángulo con el túnel reducido a unos
        pocos metros); con la horquilla a la izquierda la secuencia de
        rumbos reproduce el trazado real — subida al Casino, horquilla
        que devuelve el trazado hacia el norte, doble derecha de
        Portier, túnel largo hacia el suroeste y sección del puerto de
        vuelta a la recta principal — y el cierre exacto sale con el
        túnel como recta más larga (87 m).

    Cierre exacto:
        Las longitudes de «Aproximación a Portier» (~29.0 m) y de
        «Salida de la Chicane» (~16.7 m) se resuelven por sistema
        lineal 2x2, como las dos rectas de retorno de
        :func:`pista_por_defecto`. El resto de tramos tiene longitud
        fija. El cierre queda por debajo de 1e-6 m y la suma de
        barridos es exactamente -360°.

    La instancia devuelta lleva el atributo ``curvas_monaco``: una
    tupla de pares ``(nombre, s)`` con el nombre de cada sección y su
    posición de inicio en longitud de arco ``s`` (metros), en orden de
    recorrido; útil para la demo, la telemetría y el JSON de datos.

    Args:
        semiancho: Semiancho de la pista en metros (por defecto ``5.0``;
            la línea central no depende de él, solo los muros; con el
            valor por defecto el muro interior de la horquilla queda a
            radio 11 - 5 = 6 m, sin colapsar).

    Returns:
        Instancia cerrada y válida de ``Pista``.

    Raises:
        ValueError: Si el sistema de cierre no tiene solución única o
            da longitudes no positivas (no ocurre con estos parámetros;
            es una guarda de diseño).
    """
    rumbo0 = math.radians(70.0)

    # Tabla de tramos en orden de recorrido:
    # (nombre, kind, radio, barrido_deg, longitud_fija, n_muestras).
    # kind "recta": longitud_fija en metros (None = libre, resuelta por
    # el cierre 2x2); kind "arco": barrido en grados (negativo = derecha,
    # positivo = izquierda) y radio en metros.
    # n_muestras: ~1 punto cada 5° en arcos y ~1 cada 4 m en rectas.
    tramos_def: list[tuple[str, str, float | None, float | None, float | None, int | None]] = [
        ("Recta principal", "recta", None, None, 51.0, 13),
        ("Sainte Dévote", "arco", 14.0, -85.0, None, 18),
        ("Subida al Casino (Beau Rivage)", "recta", None, None, 16.0, 5),
        ("Casino (Massenet, izquierda)", "arco", 16.0, 115.0, None, 24),
        ("Casino (derecha)", "arco", 15.0, -70.0, None, 15),
        ("Bajada a Mirabeau", "recta", None, None, 28.0, 8),
        ("Mirabeau", "arco", 12.0, -125.0, None, 26),
        ("Aproximación a Loews", "recta", None, None, 7.0, 3),
        ("Loews (horquilla)", "arco", 11.0, 180.0, None, 37),
        ("Salida de Loews", "recta", None, None, 7.0, 3),
        ("Mirabeau Bas", "arco", 12.0, -115.0, None, 24),
        ("Aproximación a Portier", "recta", None, None, None, None),
        ("Portier (primera)", "arco", 12.0, -65.0, None, 14),
        ("Portier (entre giros)", "recta", None, None, 8.0, 3),
        ("Portier (segunda)", "arco", 12.0, -75.0, None, 16),
        ("Túnel", "recta", None, None, 87.0, 22),
        ("Nouvelle Chicane (izquierda)", "arco", 14.0, 45.0, None, 10),
        ("Nouvelle Chicane (derecha)", "arco", 14.0, -50.0, None, 11),
        ("Salida de la Chicane", "recta", None, None, None, None),
        ("Tabac", "arco", 15.0, 50.0, None, 11),
        ("Aproximación a la Piscine", "recta", None, None, 10.0, 3),
        ("Piscine (izquierda)", "arco", 18.0, 65.0, None, 14),
        ("Piscine (derecha)", "arco", 18.0, -45.0, None, 10),
        ("Salida de la Piscine", "recta", None, None, 9.0, 3),
        ("Rascasse", "arco", 12.0, -130.0, None, 27),
        ("Aproximación a Noghes", "recta", None, None, 29.0, 8),
        ("Anthony Noghes", "arco", 14.0, -55.0, None, 12),
    ]
    libres = ["Aproximación a Portier", "Salida de la Chicane"]

    # Fase 1: cierre exacto. Simular con las rectas libres en longitud 0
    # (arcos con n=2: solo importan sus extremos) y resolver 2x2.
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
            "El sistema de cierre de pista_monaco es casi singular "
            f"(det={float(np.linalg.det(matriz)):.3g})."
        )
    solucion = np.linalg.solve(matriz, np.array([-x, -y], dtype=np.float64))
    longitudes_libres = {libres[0]: float(solucion[0]), libres[1]: float(solucion[1])}
    for nombre, valor in longitudes_libres.items():
        if valor <= 0.0:
            raise ValueError(
                f"El cierre de pista_monaco da longitud no positiva para "
                f"{nombre}: {valor:.3f} m."
            )

    # Fase 2: construcción con muestreo, registrando el inicio de cada
    # tramo nombrado (posición y rumbo) para los hitos de curvas.
    tramos: list[np.ndarray] = []
    inicios_tramo: list[tuple[str, float, float]] = []
    x, y, rumbo = 0.0, 0.0, rumbo0
    for nombre, kind, radio, barrido, longitud, n in tramos_def:
        inicios_tramo.append((nombre, x, y))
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

    # Hitos de curvas: la s de inicio de cada sección nombrada, leída del
    # acumulado real de la polilínea limpia. El vértice de inicio del
    # tramo k es el último vértice mantenido antes de ese tramo (cada
    # tramo comparte su primer punto con el final del anterior).
    nombres_hitos = [
        "Recta principal",
        "Sainte Dévote",
        "Casino (Massenet, izquierda)",
        "Casino (derecha)",
        "Mirabeau",
        "Loews (horquilla)",
        "Mirabeau Bas",
        "Portier",
        "Túnel",
        "Nouvelle Chicane",
        "Tabac",
        "Piscine",
        "Rascasse",
        "Anthony Noghes",
    ]
    inicio_nombre = {
        "Recta principal": "Recta principal",
        "Sainte Dévote": "Sainte Dévote",
        "Casino (Massenet, izquierda)": "Casino (Massenet, izquierda)",
        "Casino (derecha)": "Casino (derecha)",
        "Mirabeau": "Mirabeau",
        "Loews (horquilla)": "Loews (horquilla)",
        "Mirabeau Bas": "Mirabeau Bas",
        "Portier": "Portier (primera)",
        "Túnel": "Túnel",
        "Nouvelle Chicane": "Nouvelle Chicane (izquierda)",
        "Tabac": "Tabac",
        "Piscine": "Piscine (izquierda)",
        "Rascasse": "Rascasse",
        "Anthony Noghes": "Anthony Noghes",
    }
    indice_por_tramo: dict[str, int] = {}
    mantenidos = 0
    for k, (nombre, _, _, _, _, _) in enumerate(tramos_def):
        if k == 0:
            indice_por_tramo[nombre] = 0
        else:
            indice_por_tramo[nombre] = mantenidos - 1
        mantenidos += len(tramos[k]) - (1 if k > 0 else 0)

    hitos: list[tuple[str, float]] = []
    for nombre_hito in nombres_hitos:
        nombre_tramo = inicio_nombre[nombre_hito]
        idx = indice_por_tramo[nombre_tramo]
        hitos.append((nombre_hito, float(pista.acumulado[idx])))
    pista.curvas_monaco = tuple(hitos)  # type: ignore[attr-defined]

    return pista
