"""Interfaz base abstracta para los ambientes de evaluación neuroevolutiva."""

import math
from abc import ABC, abstractmethod
from typing import Any
import numpy as np

from .red import Red


def accion_argmax(salida: np.ndarray) -> int:
    """Convierte un vector de salida en una acción discreta mediante argmax.

    Args:
        salida: Arreglo 1D con las activaciones de salida de la red.

    Returns:
        Índice entero correspondiente a la salida de mayor valor.
    """
    return int(np.argmax(salida))


def sigmoid_estable(z: float) -> float:
    """Evalúa la función logística de forma numéricamente estable.

    Utilidad compartida por los ambientes (antes duplicada en coches,
    cohetes y voladores).

    Args:
        z: Valor escalar de entrada.

    Returns:
        Valor en ``(0, 1)`` sin desbordamiento para magnitudes grandes.
    """
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class Ambiente(ABC):
    """Clase base abstracta para los ambientes de la serie de neuroevolución.

    Cada subclase concreta debe definir los atributos de clase ``nombre``,
    ``n_entradas`` y ``capas``. Si requiere funciones de activación distintas
    a las predeterminadas, puede sobrescribir ``self.red`` después de invocar
    ``super().__init__()``.
    """

    nombre: str
    n_entradas: int
    capas: list[int]
    max_pasos: int

    def __init__(self) -> None:
        """Inicializa la red neuronal asociada al ambiente."""
        self.red: Red = Red(self.capas)

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reinicia el estado interno del ambiente para comenzar un episodio.

        Nota sobre determinismo:
            Con ``seed=None``, el episodio **no** es determinista
            (``np.random.default_rng(None)``), salvo en ``Coches`` donde la
            salida es fija en ``s = 0``. El determinismo está garantizado solo
            cuando se proporciona ``seed`` explícitamente o a través de
            ``entrenar()``, que siempre pasa semilla a cada episodio.

        Args:
            seed: Semilla opcional para reproducibilidad del episodio.
        """

    @abstractmethod
    def observacion(self) -> np.ndarray:
        """Construye y devuelve el vector de observación actual.

        Returns:
            Arreglo 1D de flotantes de longitud ``self.n_entradas``.
        """

    @abstractmethod
    def paso(self, accion: Any) -> None:
        """Avanza la simulación un paso aplicando la acción indicada.

        Args:
            accion: Acción generada por ``accion_desde_salida``.
        """

    @abstractmethod
    def aptitud(self) -> float:
        """Evalúa la aptitud acumulada del individuo en el episodio actual.

        Returns:
            Valor flotante de aptitud (mayor es mejor).
        """

    @abstractmethod
    def terminado(self) -> bool:
        """Indica si el episodio ha finalizado por colisión, meta o límite.

        Returns:
            ``True`` si el episodio terminó, ``False`` en caso contrario.
        """

    @abstractmethod
    def telemetria(self) -> dict[str, Any]:
        """Devuelve métricas resumidas del episodio.

        Toda subclase debe incluir al menos las siguientes claves base:
            - ``aptitud`` (float): aptitud final del episodio.
            - ``v_max`` (float): velocidad máxima alcanzada.
            - ``t_aceleracion`` (float | None): tiempo de 0 a ``v_max`` en
              segundos, o ``None`` si no aplica.
            - ``t_frenada`` (float | None): tiempo de ``v_max`` a parado o a
              ``v_min`` en segundos, o ``None`` si no aplica.
            - ``progreso`` (float): avance normalizado en ``0..1`` (o mayor si
              el ambiente contabiliza múltiples vueltas).
            - ``pasos`` (int): cantidad de pasos ejecutados.

        Returns:
            Diccionario de telemetría del episodio.
        """

    def accion_desde_salida(self, salida: np.ndarray) -> Any:
        """Traduce el vector de salida de la red a una acción del ambiente.

        Por defecto devuelve la salida sin cambios; las subclases con espacio
        de acciones discreto pueden sobrescribir este método con
        ``accion_argmax``.

        Args:
            salida: Arreglo 1D devuelto por ``self.red.forward``.

        Returns:
            Acción lista para pasarse a ``self.paso``.
        """
        return salida

    def ejecutar_episodio(
        self,
        genoma: np.ndarray,
        max_pasos: int | None = None,
        registrar_trayectoria: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Ejecuta un episodio completo evaluando un genoma en el ambiente.

        La única fuente de verdad para el límite de pasos es ``self.max_pasos``
        (usado también por ``self.terminado()``). Si ``max_pasos`` es ``None``,
        se respeta ``self.max_pasos``; si se pasa un entero, se adopta como
        ``self.max_pasos`` del ambiente (override explícito por llamada), de
        modo que al agotar el límite ``self.terminado()`` siempre sea ``True``.

        Args:
            genoma: Arreglo 1D de parámetros de la red neuronal.
            max_pasos: Override opcional del número máximo de pasos a simular.
                Si es ``None``, utiliza ``self.max_pasos``.
            registrar_trayectoria: Si es ``True``, registra en cada paso la
                tupla ``self.posicion`` (si el ambiente expone ese atributo) o
                una copia de la observación en caso contrario.
            seed: Semilla opcional que se pasa a ``self.reset``.

        Returns:
            Diccionario con claves ``aptitud`` (float), ``telemetria`` (dict),
            ``pasos`` (int) y ``trayectoria`` (list).
        """
        if max_pasos is not None:
            self.max_pasos = int(max_pasos)
        limite_pasos = int(self.max_pasos)

        self.reset(seed=seed)
        trayectoria: list[Any] = []
        pasos = 0

        for _ in range(limite_pasos):
            if self.terminado():
                break
            obs = self.observacion()
            salida = self.red.forward(genoma, obs)
            # El ambiente traduce la salida completa según la arquitectura.
            accion = self.accion_desde_salida(salida)
            self.paso(accion)
            pasos += 1

            if registrar_trayectoria:
                if hasattr(self, "posicion"):
                    trayectoria.append(tuple(self.posicion))
                else:
                    trayectoria.append(np.asarray(obs, dtype=np.float64).copy())

        return {
            "aptitud": float(self.aptitud()),
            "telemetria": self.telemetria(),
            "pasos": pasos,
            "trayectoria": trayectoria,
        }
