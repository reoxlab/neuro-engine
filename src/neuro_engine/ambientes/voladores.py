"""Ambiente de vuelo entre columnas con huecos estilo Flappy."""

import math
from typing import Any
import numpy as np

from ..ambiente import Ambiente, sigmoid_estable
from ..red import Red

DT: float = 1.0 / 60.0
GRAVEDAD: float = 22.0
IMPULSO: float = 7.5
VEL_X: float = 3.0
ALTO_MUNDO: float = 20.0
N_COLUMNAS: int = 100
N_COLUMNAS_TECHO_FINAL: int = 2
SEPARACION_COLUMNAS: float = 8.0
ANCHO_HUECO: float = 4.0
UMBRAL_IMPULSO: float = 0.5
X_PRIMERA_COLUMNA: float = 12.0


class Voladores(Ambiente):
    """Ambiente estilo Flappy de 100 columnas con red ``6 -> 6 -> 1`` (49 parámetros).

    El agente avanza a velocidad horizontal constante ``VEL_X`` dentro de un
    canal de altura ``ALTO_MUNDO`` y decide en cada paso si aplicar un impulso
    vertical instantáneo ``IMPULSO`` o dejar actuar la gravedad ``GRAVEDAD``.

    Diseño del recorrido de columnas:
        - La columna ``i`` se ubica en ``x = 12.0 + i * SEPARACION_COLUMNAS``.
        - En las columnas ``0..97`` (todas salvo las dos últimas), el centro
          del hueco ``y_centro`` se muestrea uniformemente en ``[5, 15]``
          recortando el salto respecto a la columna anterior a un máximo de
          ``4.0`` unidades para garantizar transiciones físicamente
          alcanzables.
        - En las columnas ``98..99`` (índices 0-based; las 2 últimas columnas,
          controlado por ``N_COLUMNAS_TECHO_FINAL = 2``), cuando
          ``tramo_final_techo`` está activo, los dos huecos se colocan pegados
          al techo en ``ALTO_MUNDO - ANCHO_HUECO / 2 - 0.5`` (= ``17.5``).
          Este cambio brusco conforma el arco narrativo del atasco (dos huecos
          pegados al techo al final del recorrido): las redes que aprenden a
          oscilar en la franja media se estrellan o quedan atrapadas contra el
          techo y requieren una política capaz de sostenerse arriba sin tocar
          el borde superior. Si ``tramo_final_techo`` es ``False``, el tramo
          final sigue la regla normal.

    Coste de simulación:
        La columna 99 está en ``x = 804 m`` y a ``VEL_X = 3 m/s`` (``DT =
        1/60 s``) se requieren ``16080`` pasos para completarla. Por ello el
        límite por defecto es ``max_pasos = 17000`` (``x`` máx. ``850 m``). Un
        entrenamiento completo de voladores con los defaults cuesta hasta
        ``17000 pasos/episodio × población × generaciones``.
    """

    nombre: str = "voladores"
    n_entradas: int = 6
    capas: list[int] = [6, 6, 1]

    DT: float = DT
    GRAVEDAD: float = GRAVEDAD
    IMPULSO: float = IMPULSO
    VEL_X: float = VEL_X
    ALTO_MUNDO: float = ALTO_MUNDO
    N_COLUMNAS: int = N_COLUMNAS
    N_COLUMNAS_TECHO_FINAL: int = N_COLUMNAS_TECHO_FINAL
    SEPARACION_COLUMNAS: float = SEPARACION_COLUMNAS
    ANCHO_HUECO: float = ANCHO_HUECO
    UMBRAL_IMPULSO: float = UMBRAL_IMPULSO

    def __init__(
        self,
        max_pasos: int = 17000,
        tramo_final_techo: bool = True,
        n_columnas: int = N_COLUMNAS,
    ) -> None:
        """Inicializa el ambiente de voladores y su red neuronal.

        Args:
            max_pasos: Número máximo de pasos por episodio (por defecto
                ``17000``, con margen sobre los ``16080`` pasos necesarios para
                cruzar la columna 99 en ``x = 804 m``).
            tramo_final_techo: Si es ``True``, las últimas
                ``N_COLUMNAS_TECHO_FINAL`` columnas (98..99 para 100 columnas)
                sitúan sus huecos pegados al techo.
            n_columnas: Cantidad total de columnas del recorrido.
        """
        self.max_pasos: int = int(max_pasos)
        self.tramo_final_techo: bool = bool(tramo_final_techo)
        self.n_columnas: int = int(n_columnas)

        super().__init__()
        self.red = Red([6, 6, 1], activaciones=["tanh", "lineal"])

        self._rng: np.random.Generator = np.random.default_rng()
        self.reset()

    def _generar_columnas(self, rng: np.random.Generator) -> np.ndarray:
        """Genera las alturas centrales de los huecos de cada columna.

        Args:
            rng: Generador aleatorio propio del episodio.

        Returns:
            Arreglo 1D ``float64`` de longitud ``self.n_columnas`` con el
            centro vertical ``y_centro`` de cada hueco.
        """
        columnas = np.empty(self.n_columnas, dtype=np.float64)
        if self.n_columnas <= 0:
            return columnas

        # Para 100 columnas, 0..97 siguen la regla normal y 98..99 (las últimas
        # N_COLUMNAS_TECHO_FINAL = 2) conforman el tramo final pegado al techo.
        inicio_tramo_final = self.n_columnas - self.N_COLUMNAS_TECHO_FINAL
        y_techo = self.ALTO_MUNDO - self.ANCHO_HUECO / 2.0 - 0.5

        y_anterior = float(rng.uniform(5.0, 15.0))
        columnas[0] = y_anterior

        for i in range(1, self.n_columnas):
            if self.tramo_final_techo and i >= inicio_tramo_final:
                # Arco narrativo del atasco: huecos pegados al techo.
                y_centro = y_techo
            else:
                propuesta = float(rng.uniform(5.0, 15.0))
                y_centro = float(
                    np.clip(propuesta, y_anterior - 4.0, y_anterior + 4.0)
                )
            columnas[i] = y_centro
            y_anterior = y_centro

        return columnas

    def reset(self, seed: int | None = None) -> None:
        """Reinicia la posición del agente y genera un nuevo recorrido.

        Args:
            seed: Semilla opcional para el RNG propio del episodio.
        """
        self._rng = np.random.default_rng(seed)

        self.x: float = 0.0
        self.y: float = self.ALTO_MUNDO / 2.0
        self.vy: float = 0.0
        self.columnas: np.ndarray = self._generar_columnas(self._rng)
        self.columnas_pasadas: int = 0
        self.pasos: int = 0
        self.muerto: bool = False
        self.v_max: float = 0.0
        self.posicion: tuple[float, float] = (self.x, self.y)

    def observacion(self) -> np.ndarray:
        """Construye el vector de observación de longitud 6.

        Entradas devueltas:
            - ``[0]``: altura normalizada ``y / ALTO_MUNDO``.
            - ``[1]``: velocidad vertical ``vy / 10.0``, recortada a
              ``[-2.0, 2.0]``.
            - ``[2]``: distancia horizontal a la siguiente columna dividida por
              ``SEPARACION_COLUMNAS``, recortada a ``[0.0, 1.0]``.
            - ``[3]``: diferencia vertical ``(y_centro_siguiente - y) /
              ALTO_MUNDO``.
            - ``[4]``: distancia horizontal a la segunda columna siguiente
              dividida por ``2 * SEPARACION_COLUMNAS``, recortada a
              ``[0.0, 1.0]``.
            - ``[5]``: diferencia vertical ``(y_centro_segunda - y) /
              ALTO_MUNDO``.

        Si el agente ya superó todas las columnas, las entradas de columna
        utilizan la última columna con distancia horizontal ``0.0``.

        Returns:
            Arreglo 1D ``float64`` de longitud 6.
        """
        obs = np.empty(self.n_entradas, dtype=np.float64)
        obs[0] = float(self.y / self.ALTO_MUNDO)
        obs[1] = float(np.clip(self.vy / 10.0, -2.0, 2.0))

        if self.n_columnas <= 0:
            obs[2:] = 0.0
            return obs

        if self.columnas_pasadas >= self.n_columnas:
            dx1 = 0.0
            y1 = float(self.columnas[-1])
            dx2 = 0.0
            y2 = y1
        else:
            idx1 = self.columnas_pasadas
            x1 = X_PRIMERA_COLUMNA + idx1 * self.SEPARACION_COLUMNAS
            dx1 = x1 - self.x
            y1 = float(self.columnas[idx1])

            idx2 = idx1 + 1
            if idx2 < self.n_columnas:
                x2 = X_PRIMERA_COLUMNA + idx2 * self.SEPARACION_COLUMNAS
                dx2 = x2 - self.x
                y2 = float(self.columnas[idx2])
            else:
                dx2 = 0.0
                y2 = float(self.columnas[-1])

        obs[2] = float(np.clip(dx1 / self.SEPARACION_COLUMNAS, 0.0, 1.0))
        obs[3] = float((y1 - self.y) / self.ALTO_MUNDO)
        obs[4] = float(
            np.clip(dx2 / (2.0 * self.SEPARACION_COLUMNAS), 0.0, 1.0)
        )
        obs[5] = float((y2 - self.y) / self.ALTO_MUNDO)
        return obs

    def accion_desde_salida(self, salida: np.ndarray) -> bool:
        """Convierte la salida escalar lineal en decisión binaria de impulso.

        Args:
            salida: Arreglo 1D de longitud 1 devuelto por ``self.red.forward``.

        Returns:
            ``True`` si ``sigmoid(salida[0]) > UMBRAL_IMPULSO``, ``False`` en
            caso contrario.
        """
        return bool(sigmoid_estable(float(salida[0])) > self.UMBRAL_IMPULSO)

    def paso(self, accion: bool) -> None:
        """Avanza un paso ``DT`` aplicando impulso o gravedad y verificando colisiones.

        Args:
            accion: ``True`` para aplicar el impulso instantáneo ``IMPULSO``,
                ``False`` para caer bajo ``GRAVEDAD``.
        """
        if accion:
            self.vy = self.IMPULSO
        else:
            self.vy -= self.GRAVEDAD * self.DT

        self.y += self.vy * self.DT
        self.x += self.VEL_X * self.DT

        rapidez_v = abs(self.vy)
        if rapidez_v > self.v_max:
            self.v_max = rapidez_v

        # Colisión con suelo o techo.
        if self.y <= 0.0 or self.y >= self.ALTO_MUNDO:
            self.muerto = True
        elif self.columnas_pasadas < self.n_columnas:
            x_col = (
                X_PRIMERA_COLUMNA
                + self.columnas_pasadas * self.SEPARACION_COLUMNAS
            )
            if self.x >= x_col:
                y_centro = float(self.columnas[self.columnas_pasadas])
                semihueco = self.ANCHO_HUECO / 2.0
                if (y_centro - semihueco) <= self.y <= (y_centro + semihueco):
                    self.columnas_pasadas += 1
                else:
                    self.muerto = True

        self.posicion = (self.x, self.y)
        self.pasos += 1

    def aptitud(self) -> float:
        """Evalúa la aptitud del episodio según columnas superadas y avance.

        Mientras no se completen todas las columnas devuelve
        ``float(columnas_pasadas) + 0.01 * (x / SEPARACION_COLUMNAS)``; el
        término de desempate crece solo ``0.01`` por columna (nunca supera
        ``1.0`` por columna), de modo que el número de columnas pasadas domina
        el ordenamiento. Al completar las ``n_columnas`` (100 por defecto),
        devuelve ``float(n_columnas) + 10.0`` (``110.0`` por defecto) como
        bonificación por finalizar el circuito completo.

        Returns:
            Valor flotante de aptitud.
        """
        if self.n_columnas > 0 and self.columnas_pasadas >= self.n_columnas:
            return float(self.n_columnas) + 10.0
        return float(self.columnas_pasadas) + 0.01 * (
            self.x / self.SEPARACION_COLUMNAS
        )

    def terminado(self) -> bool:
        """Indica si el episodio terminó por muerte, meta o límite de pasos.

        Returns:
            ``True`` si el agente chocó, pasó todas las columnas o llegó a
            ``max_pasos``.
        """
        return bool(
            self.muerto
            or self.columnas_pasadas >= self.n_columnas
            or self.pasos >= self.max_pasos
        )

    def telemetria(self) -> dict[str, Any]:
        """Devuelve métricas resumidas del episodio de vuelo.

        Claves incluidas:
            - ``aptitud`` (float): aptitud final del episodio.
            - ``v_max`` (float): máxima rapidez vertical ``|vy|`` alcanzada.
            - ``t_aceleracion`` (None): no aplica en impulsos discretos.
            - ``t_frenada`` (None): no aplica en impulsos discretos.
            - ``progreso`` (float): fracción ``columnas_pasadas / n_columnas``.
            - ``pasos`` (int): pasos simulados.
            - ``columnas_pasadas`` (int): total de columnas superadas.

        Returns:
            Diccionario de telemetría del episodio.
        """
        progreso = (
            float(self.columnas_pasadas / self.n_columnas)
            if self.n_columnas > 0
            else 1.0
        )
        return {
            "aptitud": self.aptitud(),
            "v_max": float(self.v_max),
            "t_aceleracion": None,
            "t_frenada": None,
            "progreso": progreso,
            "pasos": int(self.pasos),
            "columnas_pasadas": int(self.columnas_pasadas),
        }
