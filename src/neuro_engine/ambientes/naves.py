"""Ambiente de naves esquivando meteoritos con sensores de 7 rayos."""

import math
from typing import Any
import numpy as np
from numba import njit

from ..ambiente import Ambiente, accion_argmax
from ..red import Red

DT: float = 1.0 / 60.0
ANCHO_MUNDO: float = 40.0
ALTO_MUNDO: float = 30.0
Y_NAVE: float = 3.0
VEL_NAVE: float = 12.0
RADIO_NAVE: float = 1.0
RADIO_METEORITO: float = 1.2
R_MAX: float = 15.0
ANGULOS_RAYOS_DEG: tuple[float, ...] = (
    -80.0,
    -50.0,
    -25.0,
    0.0,
    25.0,
    50.0,
    80.0,
)


@njit(cache=True)
def rayo_circulo(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    radio: float,
) -> float:
    """Calcula la distancia desde un rayo 2D hasta su impacto con un círculo.

    Resuelve ``|O + t * D - C|^2 = radio^2`` asumiendo dirección unitaria
    ``(dx, dy)``. Devuelve ``0.0`` si el origen del rayo está dentro del
    círculo y ``np.inf`` si no existe intersección hacia adelante (``t >= 0``).

    Args:
        ox: Coordenada X del origen del rayo.
        oy: Coordenada Y del origen del rayo.
        dx: Componente X de la dirección unitaria del rayo.
        dy: Componente Y de la dirección unitaria del rayo.
        cx: Coordenada X del centro del círculo.
        cy: Coordenada Y del centro del círculo.
        radio: Radio del círculo.

    Returns:
        Distancia ``t >= 0`` hasta el primer punto de contacto, o ``np.inf``.
    """
    fx = ox - cx
    fy = oy - cy
    c = fx * fx + fy * fy - radio * radio
    if c <= 0.0:
        return 0.0

    b = fx * dx + fy * dy
    disc = b * b - c
    if disc < 0.0:
        return np.inf

    t = -b - math.sqrt(disc)
    if t < 0.0:
        return np.inf
    return t


@njit(cache=True)
def _rayos_contra_circulos(
    ox: float,
    oy: float,
    dirs_x: np.ndarray,
    dirs_y: np.ndarray,
    circulos: np.ndarray,
    r_max: float,
) -> np.ndarray:
    """Calcula la distancia mínima normalizada de cada rayo contra los círculos.

    Args:
        ox: Coordenada X del origen común de los rayos.
        oy: Coordenada Y del origen común de los rayos.
        dirs_x: Arreglo 1D con las componentes X unitarias de cada rayo.
        dirs_y: Arreglo 1D con las componentes Y unitarias de cada rayo.
        circulos: Arreglo 2D de forma ``(m, 3)`` con columnas ``(x, y, radio)``.
        r_max: Alcance máximo de detección.

    Returns:
        Arreglo 1D ``float64`` con distancias normalizadas en ``[0, 1]``.
    """
    n_rayos = dirs_x.shape[0]
    n_circs = circulos.shape[0]
    salidas = np.empty(n_rayos, dtype=np.float64)
    limite = float(r_max)

    for i in range(n_rayos):
        dx = dirs_x[i]
        dy = dirs_y[i]
        d_min = limite
        for j in range(n_circs):
            t = rayo_circulo(
                ox,
                oy,
                dx,
                dy,
                circulos[j, 0],
                circulos[j, 1],
                circulos[j, 2],
            )
            if t < d_min:
                d_min = t
        salidas[i] = d_min / limite

    return salidas


class Naves(Ambiente):
    """Ambiente de evasión de meteoritos con 7 rayos y red ``7 -> 6 -> 3``.

    La nave se desplaza lateralmente a altura fija ``Y_NAVE`` eligiendo entre
    tres acciones discretas (``0=izquierda``, ``1=quieta``, ``2=derecha``)
    mediante ``accion_argmax`` sobre la salida lineal de una red de 69
    parámetros. Los 7 rayos parten desde la nave con ángulos medidos desde la
    vertical hacia arriba y detectan exclusivamente meteoritos (no detectan
    los muros laterales del mundo).
    """

    nombre: str = "naves"
    n_entradas: int = 7
    capas: list[int] = [7, 6, 3]

    DT: float = DT
    ANCHO_MUNDO: float = ANCHO_MUNDO
    ALTO_MUNDO: float = ALTO_MUNDO
    Y_NAVE: float = Y_NAVE
    VEL_NAVE: float = VEL_NAVE
    RADIO_NAVE: float = RADIO_NAVE
    RADIO_METEORITO: float = RADIO_METEORITO
    R_MAX: float = R_MAX
    ANGULOS_RAYOS_DEG: tuple[float, ...] = ANGULOS_RAYOS_DEG

    def __init__(self, max_pasos: int = 3600) -> None:
        """Inicializa el ambiente de naves, precalcula direcciones y crea la red.

        Args:
            max_pasos: Límite de pasos de supervivencia por episodio.
        """
        self.max_pasos: int = int(max_pasos)

        angulos_rad = np.deg2rad(np.array(self.ANGULOS_RAYOS_DEG, dtype=np.float64))
        # Ángulos medidos desde la vertical hacia arriba: 0 deg -> (0, 1).
        self._dirs_x: np.ndarray = np.ascontiguousarray(
            np.sin(angulos_rad), dtype=np.float64
        )
        self._dirs_y: np.ndarray = np.ascontiguousarray(
            np.cos(angulos_rad), dtype=np.float64
        )

        super().__init__()
        self.red = Red([7, 6, 3], activaciones=["tanh", "lineal"])

        self._rng: np.random.Generator = np.random.default_rng()
        self.reset()

    def _parametros_oleada(self, tiempo: float) -> tuple[float, float, int]:
        """Calcula los parámetros de dificultad según el tiempo transcurrido.

        Cada 5 segundos sube un escalón de oleada aumentando la velocidad de
        caída (con tope en ``24.0``) y reduciendo el intervalo entre
        apariciones (con piso en ``0.25`` segundos).

        Args:
            tiempo: Tiempo acumulado del episodio en segundos.

        Returns:
            Tupla ``(velocidad_caida, intervalo_aparicion, escalon)``.
        """
        escalon = int(tiempo // 5.0)
        velocidad_caida = min(24.0, 6.0 + 1.5 * escalon)
        intervalo_aparicion = max(0.25, 0.9 - 0.12 * escalon)
        return float(velocidad_caida), float(intervalo_aparicion), escalon

    def reset(self, seed: int | None = None) -> None:
        """Reinicia la nave al centro y genera 3 meteoritos iniciales.

        Args:
            seed: Semilla opcional para el RNG propio del episodio.
        """
        self._rng = np.random.default_rng(seed)

        self.x: float = 0.0
        self.meteoritos: list[tuple[float, float, float]] = []
        mitad_ancho = self.ANCHO_MUNDO / 2.0
        for _ in range(3):
            mx = float(self._rng.uniform(-mitad_ancho, mitad_ancho))
            my = float(self._rng.uniform(15.0, self.ALTO_MUNDO))
            self.meteoritos.append((mx, my, self.RADIO_METEORITO))

        self.tiempo_desde_ultimo: float = 0.0
        self.pasos: int = 0
        self.muerta: bool = False
        self.tiempo: float = 0.0
        self.meteoritos_esquivados: int = 0
        self.posicion: tuple[float, float] = (self.x, self.Y_NAVE)

    def observacion(self) -> np.ndarray:
        """Lanza los 7 rayos desde la nave contra los meteoritos circulares.

        Los rayos parten de ``(self.x, Y_NAVE)`` con ángulos
        ``ANGULOS_RAYOS_DEG`` medidos desde la vertical hacia arriba y
        detectan únicamente meteoritos, no los muros laterales del mundo.

        Returns:
            Arreglo 1D ``float64`` de longitud 7 con distancias normalizadas
            por ``R_MAX`` en ``[0, 1]``.
        """
        if not self.meteoritos:
            return np.ones(self.n_entradas, dtype=np.float64)

        circulos = np.asarray(self.meteoritos, dtype=np.float64)
        return _rayos_contra_circulos(
            self.x,
            self.Y_NAVE,
            self._dirs_x,
            self._dirs_y,
            circulos,
            self.R_MAX,
        )

    def accion_desde_salida(self, salida: np.ndarray) -> int:
        """Convierte el vector de salida en movimiento lateral discreto.

        Args:
            salida: Arreglo 1D de longitud 3 devuelto por ``self.red.forward``.

        Returns:
            Entero en ``{0, 1, 2}`` (``0=izquierda``, ``1=quieta``,
            ``2=derecha``).
        """
        return accion_argmax(salida)

    def paso(self, accion: int) -> None:
        """Avanza un paso ``DT`` moviendo la nave, generando y bajando meteoritos.

        Args:
            accion: Acción discreta en ``{0, 1, 2}`` (``0=izquierda``,
                ``1=quieta``, ``2=derecha``).
        """
        accion_int = int(accion)
        if accion_int == 0:
            vx = -self.VEL_NAVE
        elif accion_int == 2:
            vx = self.VEL_NAVE
        else:
            vx = 0.0

        mitad_ancho = self.ANCHO_MUNDO / 2.0
        limite_x = mitad_ancho - self.RADIO_NAVE
        self.x = float(np.clip(self.x + vx * self.DT, -limite_x, limite_x))

        self.tiempo += self.DT
        velocidad_caida, intervalo_aparicion, _ = self._parametros_oleada(
            self.tiempo
        )

        # Aparición de nuevos meteoritos según la oleada actual.
        self.tiempo_desde_ultimo += self.DT
        if self.tiempo_desde_ultimo >= intervalo_aparicion:
            mx = float(self._rng.uniform(-mitad_ancho, mitad_ancho))
            my = self.ALTO_MUNDO + 2.0
            self.meteoritos.append((mx, my, self.RADIO_METEORITO))
            self.tiempo_desde_ultimo = 0.0

        # Descenso, limpieza y comprobación de colisiones círculo-círculo.
        dy_caida = velocidad_caida * self.DT
        restantes: list[tuple[float, float, float]] = []
        for mx, my, mr in self.meteoritos:
            ny = my - dy_caida
            if ny < -2.0:
                self.meteoritos_esquivados += 1
            else:
                restantes.append((mx, ny, mr))
                dx_c = mx - self.x
                dy_c = ny - self.Y_NAVE
                radio_suma = self.RADIO_NAVE + mr
                if dx_c * dx_c + dy_c * dy_c <= radio_suma * radio_suma:
                    self.muerta = True

        self.meteoritos = restantes
        self.posicion = (self.x, self.Y_NAVE)
        self.pasos += 1

    def aptitud(self) -> float:
        """Devuelve el tiempo de supervivencia medido en pasos (frames vivos).

        Returns:
            Cantidad flotante de pasos sobrevividos en el episodio.
        """
        return float(self.pasos)

    def terminado(self) -> bool:
        """Indica si el episodio terminó por impacto o límite de pasos.

        Returns:
            ``True`` si la nave fue golpeada o alcanzó ``max_pasos``.
        """
        return bool(self.muerta or self.pasos >= self.max_pasos)

    def telemetria(self) -> dict[str, Any]:
        """Devuelve métricas resumidas del episodio de evasión.

        Claves incluidas:
            - ``aptitud`` (float): pasos sobrevividos.
            - ``v_max`` (None): no aplica (velocidad lateral fija discreta).
            - ``t_aceleracion`` (None): no aplica.
            - ``t_frenada`` (None): no aplica.
            - ``progreso`` (float): fracción ``pasos / max_pasos``.
            - ``pasos`` (int): pasos simulados.
            - ``oleada`` (int): escalón de dificultad actual.
            - ``meteoritos_esquivados`` (int): meteoritos que salieron por
              debajo de ``y = -2`` sin impactar.

        Returns:
            Diccionario de telemetría del episodio.
        """
        _, _, oleada = self._parametros_oleada(self.tiempo)
        progreso = (
            float(self.pasos / self.max_pasos) if self.max_pasos > 0 else 1.0
        )
        return {
            "aptitud": self.aptitud(),
            "v_max": None,
            "t_aceleracion": None,
            "t_frenada": None,
            "progreso": progreso,
            "pasos": int(self.pasos),
            "oleada": int(oleada),
            "meteoritos_esquivados": int(self.meteoritos_esquivados),
        }
