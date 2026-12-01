"""Ambiente de serpiente en tablero discreto 10x10 con acciones absolutas."""

from typing import Any
import numpy as np

from ..ambiente import Ambiente, accion_argmax
from ..red import Red

TAM: int = 10
LONGITUD_INICIAL: int = 3
PASOS_HAMBRE: int = 100
ACCIONES: tuple[str, ...] = ("arriba", "abajo", "izquierda", "derecha")
VECTORES: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))
_OPUESTAS: dict[int, int] = {0: 1, 1: 0, 2: 3, 3: 2}
_MAX_MANZANAS: int = TAM * TAM - LONGITUD_INICIAL


class Serpientes(Ambiente):
    """Ambiente de serpiente 10x10 (candidata A, acciones absolutas).

    Utiliza una red ``10 -> 8 -> 4`` (124 parámetros) con activación oculta
    ``tanh`` y salida ``lineal``, traducida a acción discreta absoluta mediante
    ``accion_argmax`` (``0=arriba``, ``1=abajo``, ``2=izquierda``,
    ``3=derecha``) en coordenadas ``(x, y)`` con el eje ``y`` apuntando hacia
    abajo.

    Advertencia sobre sobreajuste a la semilla:
        La secuencia completa de posiciones de manzanas depende del generador
        aleatorio inicializado con ``seed`` en ``reset(seed)``. Evaluar siempre
        con la misma semilla produce exactamente la misma secuencia de
        manzanas, por lo que una red evolucionada sobre una única semilla puede
        memorizar trayectorias en lugar de generalizar a secuencias nuevas.
    """

    nombre: str = "serpientes"
    n_entradas: int = 10
    capas: list[int] = [10, 8, 4]

    TAM: int = TAM
    LONGITUD_INICIAL: int = LONGITUD_INICIAL
    PASOS_HAMBRE: int = PASOS_HAMBRE
    ACCIONES: tuple[str, ...] = ACCIONES
    VECTORES: tuple[tuple[int, int], ...] = VECTORES

    def __init__(
        self,
        max_pasos: int = 2000,
        pasos_hambre: int = PASOS_HAMBRE,
    ) -> None:
        """Inicializa el ambiente de serpiente y su red neuronal.

        Args:
            max_pasos: Número máximo de pasos por episodio.
            pasos_hambre: Pasos consecutivos sin comer antes de morir de hambre.
        """
        self.max_pasos: int = int(max_pasos)
        self.pasos_hambre: int = int(pasos_hambre)

        super().__init__()
        self.red = Red([10, 8, 4], activaciones=["tanh", "lineal"])

        self._rng: np.random.Generator = np.random.default_rng()
        self.reset()

    def _manzana_nueva(self) -> tuple[int, int] | None:
        """Elige uniformemente una casilla libre del tablero con el RNG propio.

        Returns:
            Tupla ``(x, y)`` de la nueva manzana, o ``None`` si el tablero está
            completamente ocupado por el cuerpo de la serpiente.
        """
        ocupadas = set(self.cuerpo)
        libres: list[tuple[int, int]] = [
            (x, y)
            for x in range(self.TAM)
            for y in range(self.TAM)
            if (x, y) not in ocupadas
        ]
        if not libres:
            return None
        indice = int(self._rng.integers(0, len(libres)))
        return libres[indice]

    def reset(self, seed: int | None = None) -> None:
        """Reinicia la serpiente al centro mirando a la derecha y coloca manzana.

        La serpiente comienza con cabeza en ``(5, 5)`` y cuerpo
        ``[(5, 5), (4, 5), (3, 5)]`` avanzando hacia la derecha (índice ``3``
        en ``ACCIONES`` según el orden ``arriba=0, abajo=1, izquierda=2,
        derecha=3``).

        Args:
            seed: Semilla opcional para el RNG propio del episodio.
        """
        self._rng = np.random.default_rng(seed)

        self.cuerpo: list[tuple[int, int]] = [(5, 5), (4, 5), (3, 5)]
        # Índice 3 corresponde a "derecha" en ACCIONES (vector (1, 0)).
        self.direccion: int = 3
        self.manzana: tuple[int, int] | None = self._manzana_nueva()

        self.manzanas: int = 0
        self.pasos: int = 0
        self.pasos_sin_comer: int = 0
        self.muerta: bool = False
        self.tablero_lleno: bool = False
        self.causa_muerte: str | None = None
        self.posicion: tuple[int, int] = self.cuerpo[0]

    def observacion(self) -> np.ndarray:
        """Construye el vector de observación de exactamente 10 entradas.

        Entradas devueltas:
            - ``[0]``: coordenada ``x`` de la cabeza normalizada ``hx / (TAM - 1)``.
            - ``[1]``: coordenada ``y`` de la cabeza normalizada ``hy / (TAM - 1)``.
            - ``[2]``: componente ``dx`` de la dirección actual en ``[-1, 1]``.
            - ``[3]``: componente ``dy`` de la dirección actual en ``[-1, 1]``.
            - ``[4]``: signo relativo a la manzana en ``x`` en ``{-1, 0, 1}``
              (``0.0`` si no hay manzana).
            - ``[5]``: signo relativo a la manzana en ``y`` en ``{-1, 0, 1}``
              (``0.0`` si no hay manzana).
            - ``[6]``: peligro en la casilla de arriba (``1.0`` si pared o
              cuerpo, ``0.0`` si libre).
            - ``[7]``: peligro en la casilla de abajo.
            - ``[8]``: peligro en la casilla de la izquierda.
            - ``[9]``: peligro en la casilla de la derecha.

        Returns:
            Arreglo 1D ``float64`` de longitud 10.
        """
        hx, hy = self.cuerpo[0]
        dx, dy = self.VECTORES[self.direccion]

        if self.manzana is not None:
            mx, my = self.manzana
            rel_x = float((mx > hx) - (mx < hx))
            rel_y = float((my > hy) - (my < hy))
        else:
            rel_x = 0.0
            rel_y = 0.0

        ocupadas = set(self.cuerpo[:-1])
        if self.manzana is not None and self.manzana == self.cuerpo[-1]:
            ocupadas.add(self.cuerpo[-1])
        obs = np.empty(self.n_entradas, dtype=np.float64)
        obs[0] = float(hx / (self.TAM - 1))
        obs[1] = float(hy / (self.TAM - 1))
        obs[2] = float(dx)
        obs[3] = float(dy)
        obs[4] = rel_x
        obs[5] = rel_y

        for idx, (vx, vy) in enumerate(self.VECTORES):
            nx = hx + vx
            ny = hy + vy
            peligro = (
                nx < 0
                or nx >= self.TAM
                or ny < 0
                or ny >= self.TAM
                or (nx, ny) in ocupadas
            )
            obs[6 + idx] = 1.0 if peligro else 0.0

        return obs

    def accion_desde_salida(self, salida: np.ndarray) -> int:
        """Selecciona la acción discreta absoluta mediante ``accion_argmax``.

        Args:
            salida: Arreglo 1D de longitud 4 devuelto por ``self.red.forward``.

        Returns:
            Entero en ``{0, 1, 2, 3}`` (``0=arriba``, ``1=abajo``,
            ``2=izquierda``, ``3=derecha``).
        """
        return accion_argmax(salida)

    def paso(self, accion: int) -> None:
        """Ejecuta un movimiento discreto en el tablero 10x10.

        Regla de giro: si ``accion`` es la dirección exactamente opuesta a la
        dirección actual, se ignora y la serpiente continúa recto (no puede
        darse la vuelta sobre sí misma en un solo paso).

        Args:
            accion: Índice de acción en ``{0, 1, 2, 3}``.
        """
        accion_int = int(accion)
        if accion_int in _OPUESTAS and accion_int != _OPUESTAS[self.direccion]:
            self.direccion = accion_int

        dx, dy = self.VECTORES[self.direccion]
        hx, hy = self.cuerpo[0]
        nueva_cabeza = (hx + dx, hy + dy)
        nx, ny = nueva_cabeza

        come = self.manzana is not None and nueva_cabeza == self.manzana

        # Colisión contra los bordes del tablero.
        if nx < 0 or nx >= self.TAM or ny < 0 or ny >= self.TAM:
            self.muerta = True
            self.causa_muerte = "pared"
            self.pasos += 1
            self.posicion = self.cuerpo[0]
            return

        # Colisión contra el cuerpo: si no come, la cola se libera este paso.
        cuerpo_colision = self.cuerpo if come else self.cuerpo[:-1]
        if nueva_cabeza in cuerpo_colision:
            self.muerta = True
            self.causa_muerte = "cuerpo"
            self.pasos += 1
            self.posicion = self.cuerpo[0]
            return

        # Movimiento válido.
        self.cuerpo.insert(0, nueva_cabeza)
        if come:
            self.manzanas += 1
            self.pasos_sin_comer = 0
            if self.manzanas >= _MAX_MANZANAS:
                self.manzana = None
                self.tablero_lleno = True
            else:
                self.manzana = self._manzana_nueva()
        else:
            self.cuerpo.pop()
            self.pasos_sin_comer += 1
            if self.pasos_sin_comer >= self.pasos_hambre:
                self.muerta = True
                self.causa_muerte = "hambre"

        self.posicion = self.cuerpo[0]
        self.pasos += 1

    def aptitud(self) -> float:
        """Calcula la aptitud priorizando comer manzanas sobre sobrevivir.

        Usa ``100.0 * manzanas + 0.1 * pasos``: comer pesa mil veces más por
        unidad que dar un paso, evitando que el truco degenerado de girar en
        círculos sin buscar comida domine la selección.

        Returns:
            Valor flotante de aptitud.
        """
        return float(100.0 * self.manzanas + 0.1 * self.pasos)

    def terminado(self) -> bool:
        """Indica si el episodio concluyó por muerte, tablero lleno o límite.

        Returns:
            ``True`` si la serpiente murió, llenó el tablero o alcanzó
            ``max_pasos``.
        """
        return bool(
            self.muerta or self.tablero_lleno or self.pasos >= self.max_pasos
        )

    def telemetria(self) -> dict[str, Any]:
        """Devuelve métricas resumidas del episodio de serpiente.

        Claves incluidas:
            - ``aptitud`` (float): aptitud final del episodio.
            - ``v_max`` (None): no aplica en tablero discreto de paso unitario.
            - ``t_aceleracion`` (None): no aplica en tablero discreto.
            - ``t_frenada`` (None): no aplica en tablero discreto.
            - ``progreso`` (float): fracción ``manzanas / 97.0`` del tablero.
            - ``pasos`` (int): pasos simulados.
            - ``manzanas`` (int): cantidad de manzanas comidas.
            - ``causa_muerte`` (str | None): ``"pared"``, ``"cuerpo"``,
              ``"hambre"`` o ``None``.
            - ``longitud`` (int): longitud actual del cuerpo.

        Returns:
            Diccionario de telemetría del episodio.
        """
        return {
            "aptitud": self.aptitud(),
            "v_max": None,
            "t_aceleracion": None,
            "t_frenada": None,
            "progreso": float(self.manzanas / float(_MAX_MANZANAS)),
            "pasos": int(self.pasos),
            "manzanas": int(self.manzanas),
            "causa_muerte": self.causa_muerte,
            "longitud": int(len(self.cuerpo)),
        }
