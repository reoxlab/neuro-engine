"""Módulo de red neuronal feedforward con genoma plano acelerada con Numba."""

import math
import numpy as np
from numba import njit

MAX_ANCHO: int = 32

_CODIGOS_ACTIVACION: dict[str, int] = {
    "tanh": 0,
    "sigmoid": 1,
    "lineal": 2,
}


def _codigo_activacion(nombre: str) -> int:
    """Devuelve el código numérico correspondiente a una función de activación.

    Args:
        nombre: Nombre de la activación ("tanh", "sigmoid" o "lineal").

    Returns:
        Código entero asociado (0 = tanh, 1 = sigmoid, 2 = lineal).

    Raises:
        ValueError: Si el nombre no corresponde a una activación soportada.
    """
    if nombre not in _CODIGOS_ACTIVACION:
        raise ValueError(
            f"Activación desconocida: {nombre!r}. "
            "Valores válidos: 'tanh', 'sigmoid', 'lineal'."
        )
    return _CODIGOS_ACTIVACION[nombre]


def contar_parametros(capas: list[int]) -> int:
    """Calcula el número total de parámetros (pesos y sesgos) de la red.

    Suma ``(n_in + 1) * n_out`` para cada par de capas consecutivas.

    Args:
        capas: Lista de tamaños de capa, desde la entrada hasta la salida.

    Returns:
        Cantidad total de parámetros flotantes del genoma.

    Raises:
        ValueError: Si hay menos de 2 capas o algún tamaño no es positivo.
    """
    if len(capas) < 2:
        raise ValueError("La red debe tener al menos 2 capas (entrada y salida).")
    if any(n <= 0 for n in capas):
        raise ValueError("Todos los tamaños de capa deben ser enteros positivos.")

    total = 0
    for i in range(len(capas) - 1):
        total += (capas[i] + 1) * capas[i + 1]
    return int(total)


def offsets_capas(capas: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Calcula los desplazamientos y tamaños de cada capa dentro del genoma plano.

    Dentro de cada capa se almacena primero la matriz de pesos ``W`` en orden
    fila-major (filas = entradas, columnas = salidas) y a continuación el vector
    de sesgos ``b``.

    Args:
        capas: Lista de tamaños de capa.

    Returns:
        Tupla ``(inicios, tamanos)`` de arreglos NumPy ``int64``:
        ``inicios[i]`` es el índice inicial de la capa ``i`` en el genoma y
        ``tamanos[i]`` es su número de parámetros.

    Raises:
        ValueError: Si hay menos de 2 capas o algún tamaño no es positivo.
    """
    if len(capas) < 2:
        raise ValueError("La red debe tener al menos 2 capas (entrada y salida).")
    if any(n <= 0 for n in capas):
        raise ValueError("Todos los tamaños de capa deben ser enteros positivos.")

    n_trans = len(capas) - 1
    inicios = np.empty(n_trans, dtype=np.int64)
    tamanos = np.empty(n_trans, dtype=np.int64)

    acumulado = 0
    for i in range(n_trans):
        n_params = (capas[i] + 1) * capas[i + 1]
        inicios[i] = acumulado
        tamanos[i] = n_params
        acumulado += n_params

    return inicios, tamanos


@njit(cache=True)
def forward_jit(
    genoma: np.ndarray,
    x: np.ndarray,
    capas_arr: np.ndarray,
    offsets_arr: np.ndarray,
    activaciones_arr: np.ndarray,
) -> np.ndarray:
    """Ejecuta la propagación hacia adelante de la red compilada con Numba.

    Utiliza dos arreglos temporales de tamaño fijo ``MAX_ANCHO = 32`` para
    evitar asignaciones por capa. Funciona para cualquier número de capas >= 2
    con anchos <= 32.

    Args:
        genoma: Arreglo 1D de flotantes con los pesos y sesgos concatenados.
        x: Vector de entrada 1D de longitud ``capas_arr[0]``.
        capas_arr: Arreglo ``int64`` con el número de neuronas de cada capa.
        offsets_arr: Arreglo ``int64`` con el índice inicial de cada capa en ``genoma``.
        activaciones_arr: Arreglo ``int64`` con el código de activación de cada
            capa de salida (0 = tanh, 1 = sigmoid, 2 = lineal).

    Returns:
        Arreglo 1D ``float64`` con la salida de la última capa.
    """
    n_capas = capas_arr.shape[0]
    actual = np.empty(MAX_ANCHO, dtype=np.float64)
    siguiente = np.empty(MAX_ANCHO, dtype=np.float64)

    n_entrada = capas_arr[0]
    for i in range(n_entrada):
        actual[i] = x[i]

    for capa in range(n_capas - 1):
        n_in = capas_arr[capa]
        n_out = capas_arr[capa + 1]
        off = offsets_arr[capa]
        off_b = off + n_in * n_out
        act = activaciones_arr[capa]

        for j in range(n_out):
            acc = genoma[off_b + j]
            for i in range(n_in):
                acc += actual[i] * genoma[off + i * n_out + j]

            if act == 0:
                siguiente[j] = math.tanh(acc)
            elif act == 1:
                if acc >= 0.0:
                    siguiente[j] = 1.0 / (1.0 + math.exp(-acc))
                else:
                    ez = math.exp(acc)
                    siguiente[j] = ez / (1.0 + ez)
            else:
                siguiente[j] = acc

        actual, siguiente = siguiente, actual

    n_salida = capas_arr[n_capas - 1]
    salida = np.empty(n_salida, dtype=np.float64)
    for j in range(n_salida):
        salida[j] = actual[j]
    return salida


class Red:
    """Red neuronal feedforward parametrizada por un genoma plano."""

    def __init__(
        self,
        capas: list[int],
        activaciones: list[str] | None = None,
    ) -> None:
        """Inicializa la arquitectura de la red y precalcula sus metadatos.

        Args:
            capas: Lista de tamaños de capa (mínimo 2 capas, anchos en ``1..32``).
            activaciones: Lista de nombres de activación a partir de la segunda
                capa. Si es ``None``, utiliza ``"tanh"`` en todas las capas
                ocultas y ``"lineal"`` en la capa de salida.

        Raises:
            ValueError: Si la arquitectura supera ``MAX_ANCHO``, tiene menos de
                2 capas, o las activaciones son inválidas.
        """
        if len(capas) < 2:
            raise ValueError("La red debe tener al menos 2 capas (entrada y salida).")
        if any(n <= 0 or n > MAX_ANCHO for n in capas):
            raise ValueError(
                f"Cada capa debe tener entre 1 y {MAX_ANCHO} neuronas."
            )

        self.capas: list[int] = [int(n) for n in capas]
        self.n_parametros: int = contar_parametros(self.capas)

        n_salidas = len(self.capas) - 1
        if activaciones is None:
            self.nombres_activacion: list[str] = ["tanh"] * (n_salidas - 1) + ["lineal"]
        else:
            if len(activaciones) != n_salidas:
                raise ValueError(
                    f"Se esperaban {n_salidas} activaciones, se recibieron {len(activaciones)}."
                )
            self.nombres_activacion = list(activaciones)

        codigos = [_codigo_activacion(nombre) for nombre in self.nombres_activacion]

        self._capas_arr: np.ndarray = np.asarray(self.capas, dtype=np.int64)
        self._offsets_arr, self._tamanos_arr = offsets_capas(self.capas)
        self._activaciones_arr: np.ndarray = np.asarray(codigos, dtype=np.int64)

    def forward(self, genoma: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Valida dimensiones y evalúa la red sobre la entrada ``x``.

        Args:
            genoma: Arreglo 1D de longitud ``self.n_parametros``.
            x: Vector de entrada 1D de longitud ``self.capas[0]``.

        Returns:
            Arreglo 1D ``float64`` con la salida de la última capa.

        Raises:
            ValueError: Si ``genoma`` o ``x`` no tienen la forma esperada.
        """
        genoma_arr = np.asarray(genoma, dtype=np.float64)
        x_arr = np.asarray(x, dtype=np.float64)

        if genoma_arr.ndim != 1 or genoma_arr.shape[0] != self.n_parametros:
            raise ValueError(
                f"El genoma debe ser 1D de longitud {self.n_parametros}, "
                f"recibido forma {genoma_arr.shape}."
            )
        if x_arr.ndim != 1 or x_arr.shape[0] != self.capas[0]:
            raise ValueError(
                f"La entrada debe ser 1D de longitud {self.capas[0]}, "
                f"recibida forma {x_arr.shape}."
            )

        return forward_jit(
            genoma_arr,
            x_arr,
            self._capas_arr,
            self._offsets_arr,
            self._activaciones_arr,
        )

    def activaciones(self, genoma: np.ndarray, x: np.ndarray) -> list[np.ndarray]:
        """Devuelve las activaciones de cada capa (entrada + ocultas + salida).

        Misma semántica que :meth:`forward` (mismo layout de pesos del
        genoma y mismas funciones de activación por capa), pero en lugar de
        devolver solo la salida devuelve la lista completa: la entrada
        tal cual, cada capa oculta tras su activación y la salida lineal.
        Pensado para visualizar la red (p. ej. el panel de la vista pygame).

        Args:
            genoma: Arreglo 1D de longitud ``self.n_parametros``.
            x: Vector de entrada 1D de longitud ``self.capas[0]``.

        Returns:
            Lista de arreglos ``float64`` con una entrada por capa:
            ``[x, h1, ..., salida]``, de longitudes ``self.capas``.

        Raises:
            ValueError: Si ``genoma`` o ``x`` no tienen la forma esperada.
        """
        genoma_arr = np.asarray(genoma, dtype=np.float64)
        x_arr = np.asarray(x, dtype=np.float64)

        if genoma_arr.ndim != 1 or genoma_arr.shape[0] != self.n_parametros:
            raise ValueError(
                f"El genoma debe ser 1D de longitud {self.n_parametros}, "
                f"recibido forma {genoma_arr.shape}."
            )
        if x_arr.ndim != 1 or x_arr.shape[0] != self.capas[0]:
            raise ValueError(
                f"La entrada debe ser 1D de longitud {self.capas[0]}, "
                f"recibida forma {x_arr.shape}."
            )

        capas_out: list[np.ndarray] = [np.array(x_arr, dtype=np.float64, copy=True)]
        actual = x_arr
        for capa in range(len(self.capas) - 1):
            n_in = self.capas[capa]
            n_out = self.capas[capa + 1]
            off = int(self._offsets_arr[capa])
            off_b = off + n_in * n_out
            # Layout fila-major: W[i, j] = genoma[off + i * n_out + j].
            w = genoma_arr[off:off + n_in * n_out].reshape(n_in, n_out)
            b = genoma_arr[off_b:off_b + n_out]
            z = actual @ w + b

            act = self.nombres_activacion[capa]
            if act == "tanh":
                siguiente = np.tanh(z)
            elif act == "sigmoid":
                # Estable: usa |z| para no desbordar exp.
                siguiente = np.where(
                    z >= 0.0,
                    1.0 / (1.0 + np.exp(-np.abs(z))),
                    np.exp(z) / (1.0 + np.exp(z)),
                )
            else:  # "lineal"
                siguiente = z

            capas_out.append(np.array(siguiente, dtype=np.float64, copy=True))
            actual = siguiente

        return capas_out

    def genoma_aleatorio(self, rng: np.random.Generator) -> np.ndarray:
        """Genera un genoma aleatorio con todos los genes (pesos y sesgos) en N(0, 0.7).

        Unificado con ``evolucion.inicializar_poblacion`` para muestrear toda
        la red con la misma distribución inicial.

        Args:
            rng: Generador de números aleatorios de NumPy.

        Returns:
            Arreglo 1D ``float64`` de longitud ``self.n_parametros``.
        """
        return rng.normal(0.0, 0.7, size=self.n_parametros)
