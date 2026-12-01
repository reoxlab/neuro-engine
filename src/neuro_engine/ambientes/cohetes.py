"""Ambiente de aterrizaje vertical 2D de cohetes para neuroevolución."""

import math
from typing import Any
import numpy as np

from ..ambiente import Ambiente, sigmoid_estable
from ..red import Red

DT: float = 1.0 / 60.0
GRAVEDAD: float = 9.8
EMPUJE_MAX: float = 22.0
GIRO_MAX: float = 2.0
COMBUSTIBLE_INICIAL: float = 100.0
CONSUMO: float = 12.0
ALTURA_INICIAL: float = 120.0
ANCHO_MUNDO: float = 120.0
X_PLATAFORMA: float = 0.0
ANCHO_PLATAFORMA: float = 12.0

#: Niveles conocidos del ambiente (referencia de diseño: serie PA-02 de PreAlpha).
NIVELES_VALIDOS: tuple[str, ...] = ("base", "torre", "invertido", "viento")
#: Altura de la cara superior de la torre (nivel 2) sobre el suelo.
ALTURA_TORRE: float = 15.0
#: Ancho de la cara superior de la torre (nivel 2): la mitad que la plataforma base.
ANCHO_TORRE: float = 6.0
#: Viento lateral por defecto del nivel 6 (aceleración horizontal en m/s^2).
VIENTO_NIVEL: float = 3.0
#: Ángulo inicial del nivel invertido (nivel 3): cohete boca abajo.
ANGULO_INVERTIDO: float = math.pi


class Cohetes(Ambiente):
    """Ambiente de aterrizaje vertical 2D con red ``7 -> 8 -> 2`` (82 parámetros).

    El cohete inicia a altura ``ALTURA_INICIAL`` con posición horizontal,
    velocidad lateral y ángulo aleatorios (controlados por un RNG propio del
    episodio) y debe descender de forma controlada sobre la plataforma situada
    en ``(X_PLATAFORMA, 0.0)`` administrando un depósito finito de combustible.

    La red neuronal utiliza activación ``tanh`` en la capa oculta y ``lineal``
    en la salida; ``accion_desde_salida`` convierte la salida en ``(empuje,
    giro)`` mediante ``sigmoid`` y ``tanh`` respectivamente.

    Niveles (parámetro ``nivel``; todos desactivados por defecto salvo el base):

    - ``"base"`` (nivel 1): aterrizaje en la plataforma del suelo, ancho 12.
    - ``"torre"`` (nivel 2, referencia PreAlpha ~24.7 % de éxito): la
      plataforma válida es la cara superior de una torre de altura
      ``ALTURA_TORRE`` (15 m) y ancho ``ANCHO_TORRE`` (6 m). Solo cuenta como
      aterrizaje tocar esa cara superior descendiendo; tocar el suelo fuera de
      la torre es un choque (aptitud -100). No se modela colisión lateral con
      la torre: un cohete puede pasar por debajo de su cara superior fuera de
      su ancho y seguir cayendo.
    - ``"invertido"`` (nivel 3): el cohete arranca boca abajo, con ángulo
      inicial ``pi`` ± 0.3 rad, y debe recuperar la actitud antes de aterrizar.
      La observación recorta el ángulo a ``[-2, 2]``, así que la magnitud se
      pierde, pero el signo de la corrección SÍ está en ``obs[3] = ±2`` desde
      ``t=0``: un ángulo inicial ``pi - 0.3`` se lee ``+2.0`` y ``pi + 0.3``
      (envuelto a ``-pi + 0.3``) se lee ``-2.0``.
    - ``"viento"`` (nivel 6): añade la aceleración lateral constante
      ``viento`` (m/s^2) a la dinámica horizontal. Con ``viento=0.0`` el
      comportamiento es bit a bit idéntico al base. El valor de referencia del
      nivel es ``VIENTO_NIVEL`` (3.0 m/s^2, ~30 % de la gravedad).

    Los niveles comparten la misma interfaz de observación (7 entradas) y de
    acción (empuje, giro), la misma red de 82 parámetros y la misma semilla por
    episodio, de modo que el motor de neuroevolución no cambia.
    """

    nombre: str = "cohetes"
    n_entradas: int = 7
    capas: list[int] = [7, 8, 2]

    DT: float = DT
    GRAVEDAD: float = GRAVEDAD
    EMPUJE_MAX: float = EMPUJE_MAX
    GIRO_MAX: float = GIRO_MAX
    COMBUSTIBLE_INICIAL: float = COMBUSTIBLE_INICIAL
    CONSUMO: float = CONSUMO
    ALTURA_INICIAL: float = ALTURA_INICIAL
    ANCHO_MUNDO: float = ANCHO_MUNDO
    X_PLATAFORMA: float = X_PLATAFORMA
    ANCHO_PLATAFORMA: float = ANCHO_PLATAFORMA
    ALTURA_TORRE: float = ALTURA_TORRE
    ANCHO_TORRE: float = ANCHO_TORRE
    VIENTO_NIVEL: float = VIENTO_NIVEL
    ANGULO_INVERTIDO: float = ANGULO_INVERTIDO

    def __init__(
        self,
        max_pasos: int = 1800,
        semilla_episodio: int | None = None,
        nivel: str = "base",
        viento: float = 0.0,
    ) -> None:
        """Inicializa el ambiente de cohetes y su red neuronal.

        Args:
            max_pasos: Número máximo de pasos antes de dar el episodio por
                fallido si el cohete no toca el suelo.
            semilla_episodio: Semilla predeterminada usada en ``reset`` cuando
                no se pasa una semilla explícita.
            nivel: Nivel del entorno (``"base"``, ``"torre"``, ``"invertido"``
                o ``"viento"``). El base es el aterrizaje en el suelo.
            viento: Aceleración lateral constante en m/s^2 (positiva empuja
                hacia +x). Solo tiene efecto con ``nivel="viento"``; con 0.0
                el comportamiento es idéntico al base.

        Raises:
            ValueError: Si ``nivel`` no es uno de ``NIVELES_VALIDOS``.
        """
        if nivel not in NIVELES_VALIDOS:
            raise ValueError(
                f"nivel desconocido: {nivel!r} (válidos: {list(NIVELES_VALIDOS)})"
            )
        self.nivel: str = nivel
        # Nombre distinto de ``viento`` a propósito: entrenar() lee
        # ``ambiente.viento`` esperando el objeto clima de coches.
        self.viento_lateral: float = float(viento)
        self.max_pasos: int = int(max_pasos)
        self.semilla_episodio: int | None = semilla_episodio

        super().__init__()
        self.red = Red([7, 8, 2], activaciones=["tanh", "lineal"])

        self._rng: np.random.Generator = np.random.default_rng(semilla_episodio)
        self.reset(seed=semilla_episodio)

    def reset(self, seed: int | None = None) -> None:
        """Reinicia el episodio con condiciones iniciales generadas por RNG propio.

        En el nivel ``"invertido"`` el ángulo inicial es ``pi`` más la misma
        desviación uniforme en ``[-0.3, 0.3]`` del base, de modo que el flujo
        del RNG no cambia respecto al base (solo se desplaza el ángulo).

        Args:
            seed: Semilla opcional para el generador del episodio. Si es
                ``None``, se utiliza ``self.semilla_episodio``.
        """
        semilla = self.semilla_episodio if seed is None else seed
        self._rng = np.random.default_rng(semilla)

        self.x: float = float(self._rng.uniform(-40.0, 40.0))
        self.y: float = float(self.ALTURA_INICIAL)
        self.vx: float = float(self._rng.uniform(-5.0, 5.0))
        self.vy: float = 0.0
        desviacion_angulo = float(self._rng.uniform(-0.3, 0.3))
        if self.nivel == "invertido":
            self.angulo: float = math.atan2(
                math.sin(self.ANGULO_INVERTIDO + desviacion_angulo),
                math.cos(self.ANGULO_INVERTIDO + desviacion_angulo),
            )
        else:
            self.angulo = desviacion_angulo
        self.velocidad_angular: float = 0.0
        self.combustible: float = float(self.COMBUSTIBLE_INICIAL)

        self.pasos: int = 0
        self.aterrizado: bool = False
        self.estrellado: bool = False
        self._fuera_de_limites: bool = False
        self._suelo_fuera_torre: bool = False
        self._aterrizado_en_torre: bool = False

        self.v_max: float = math.hypot(self.vx, self.vy)
        self.t_aceleracion: float | None = None
        self.velocidad_impacto: float | None = None
        self.angulo_final: float | None = None
        self.distancia_final: float | None = None

        self.posicion: tuple[float, float] = (self.x, self.y)

    def observacion(self) -> np.ndarray:
        """Construye el vector de observación normalizado de longitud 7.

        Entradas devueltas:
            - ``[0]``: altura normalizada ``y / ALTURA_INICIAL``, recortada a
              ``[0.0, 2.0]``.
            - ``[1]``: velocidad vertical ``vy / 20.0``, recortada a
              ``[-2.0, 2.0]``.
            - ``[2]``: velocidad horizontal ``vx / 20.0``, recortada a
              ``[-2.0, 2.0]``.
            - ``[3]``: ángulo respecto a la vertical ``angulo / 1.0`` (en rad,
              envuelto en ``[-pi, pi]``), recortado a ``[-2.0, 2.0]``.
            - ``[4]``: velocidad angular normalizada ``velocidad_angular /
              GIRO_MAX``, recortada a ``[-2.0, 2.0]``.
            - ``[5]``: desplazamiento horizontal a la plataforma
              ``(x - X_PLATAFORMA) / (ANCHO_MUNDO / 2)``, recortado a
              ``[-2.0, 2.0]``.
            - ``[6]``: combustible restante ``combustible /
              COMBUSTIBLE_INICIAL``, recortado a ``[0.0, 1.0]``.

        Returns:
            Arreglo 1D ``float64`` de longitud 7.
        """
        obs = np.empty(self.n_entradas, dtype=np.float64)
        obs[0] = float(np.clip(self.y / self.ALTURA_INICIAL, 0.0, 2.0))
        obs[1] = float(np.clip(self.vy / 20.0, -2.0, 2.0))
        obs[2] = float(np.clip(self.vx / 20.0, -2.0, 2.0))
        obs[3] = float(np.clip(self.angulo / 1.0, -2.0, 2.0))
        obs[4] = float(np.clip(self.velocidad_angular / self.GIRO_MAX, -2.0, 2.0))
        obs[5] = float(
            np.clip(
                (self.x - self.X_PLATAFORMA) / (self.ANCHO_MUNDO / 2.0),
                -2.0,
                2.0,
            )
        )
        obs[6] = float(
            np.clip(self.combustible / self.COMBUSTIBLE_INICIAL, 0.0, 1.0)
        )
        return obs

    def accion_desde_salida(self, salida: np.ndarray) -> tuple[float, float]:
        """Convierte la salida lineal de la red en ``(empuje, giro)``.

        Aplica ``sigmoid`` estable a ``salida[0]`` para obtener empuje en
        ``[0, 1]`` y ``tanh`` a ``salida[1]`` para el giro en ``[-1, 1]``.

        Args:
            salida: Arreglo 1D de longitud 2 devuelto por ``self.red.forward``.

        Returns:
            Tupla ``(empuje, giro)`` lista para ``self.paso``.
        """
        empuje = sigmoid_estable(float(salida[0]))
        giro = math.tanh(float(salida[1]))
        return empuje, giro

    def _sobre_torre(self) -> bool:
        """Indica si el cohete está sobre la cara superior de la torre.

        Returns:
            ``True`` si la posición horizontal cae dentro del ancho de la
            torre (``ANCHO_TORRE`` centrado en ``X_PLATAFORMA``).
        """
        return abs(self.x - self.X_PLATAFORMA) <= self.ANCHO_TORRE / 2.0

    def _registrar_contacto(self, y_contacto: float) -> None:
        """Registra un aterrizaje válido y congela las métricas de impacto.

        Args:
            y_contacto: Altura a la que se fija el cohete al tocar la
                superficie de aterrizaje (0.0 en el suelo, ``ALTURA_TORRE``
                en la torre).
        """
        self.y = float(y_contacto)
        self.aterrizado = True
        self.velocidad_impacto = abs(self.vy)
        self.angulo_final = abs(self.angulo)
        self.distancia_final = abs(self.x - self.X_PLATAFORMA)

    def paso(self, accion: tuple[float, float]) -> None:
        """Avanza un paso ``DT`` integrando combustible, rotación y traslación.

        La métrica ``t_aceleracion`` se mantiene en ``None`` porque el problema
        de aterrizaje vertical no define un arranque horizontal desde reposo.
        En el nivel base el indicador ``aterrizado`` pasa a ``True`` en cuanto
        el cohete toca el suelo (``y <= 0``), en cualquier punto y orientación;
        la aptitud penaliza distancia a la plataforma, velocidad de impacto y
        ángulo. En el nivel ``"torre"`` solo cuenta el contacto descendente
        con la cara superior de la torre, y solo si el cohete venía desde
        arriba de esa cara (``y_prev >= ALTURA_TORRE``); entrar por el lado o
        desde debajo no aterriza. Tocar el suelo fuera de ella es un
        choque. En el nivel ``"viento"`` la aceleración lateral ``viento`` se
        suma a la aceleración horizontal en cada paso.

        Args:
            accion: Tupla ``(empuje, giro)`` con ``empuje`` en ``[0, 1]`` y
                ``giro`` en ``[-1, 1]``.
        """
        empuje = float(np.clip(float(accion[0]), 0.0, 1.0))
        giro = float(np.clip(float(accion[1]), -1.0, 1.0))

        # Si no queda combustible, el motor deja de generar empuje.
        empuje_efectivo = empuje if self.combustible > 0.0 else 0.0
        self.combustible = max(
            0.0,
            self.combustible - self.CONSUMO * empuje_efectivo * self.DT,
        )

        # Dinámica rotacional con ángulo envuelto a [-pi, pi].
        self.velocidad_angular = giro * self.GIRO_MAX
        self.angulo = math.atan2(
            math.sin(self.angulo + self.velocidad_angular * self.DT),
            math.cos(self.angulo + self.velocidad_angular * self.DT),
        )

        # Dinámica traslacional 2D con gravedad hacia abajo. El viento es una
        # aceleración lateral constante que solo actúa en el nivel "viento";
        # en los demás niveles se ignora aunque viento_lateral sea distinto
        # de cero (con viento=0.0 no altera nada en ningún nivel).
        acel_motor = self.EMPUJE_MAX * empuje_efectivo
        ax = math.sin(self.angulo) * acel_motor + (
            self.viento_lateral if self.nivel == "viento" else 0.0
        )
        ay = -self.GRAVEDAD + math.cos(self.angulo) * acel_motor

        self.vx += ax * self.DT
        self.vy += ay * self.DT
        # Altura antes de integrar la posición: la torre solo acepta el
        # aterrizaje si el cohete venía desde arriba de su cara superior.
        y_prev = self.y
        self.x += self.vx * self.DT
        self.y += self.vy * self.DT

        rapidez = math.hypot(self.vx, self.vy)
        if rapidez > self.v_max:
            self.v_max = rapidez

        self.pasos += 1

        # Evaluación de contacto con el suelo, límites laterales y tiempo límite.
        if self.nivel == "torre":
            if (
                self.y <= self.ALTURA_TORRE
                and y_prev >= self.ALTURA_TORRE
                and self.vy <= 0.0
                and self._sobre_torre()
            ):
                self._registrar_contacto(self.ALTURA_TORRE)
                self._aterrizado_en_torre = True
            elif self.y <= 0.0:
                self.y = 0.0
                self.estrellado = True
                self._suelo_fuera_torre = True
                self.velocidad_impacto = abs(self.vy)
                self.angulo_final = abs(self.angulo)
                self.distancia_final = abs(self.x - self.X_PLATAFORMA)
            elif abs(self.x) > self.ANCHO_MUNDO / 2.0 + 20.0:
                self.estrellado = True
                self._fuera_de_limites = True
            elif self.pasos >= self.max_pasos:
                self.estrellado = True
        elif self.y <= 0.0:
            self._registrar_contacto(0.0)
        elif abs(self.x) > self.ANCHO_MUNDO / 2.0 + 20.0:
            self.estrellado = True
            self._fuera_de_limites = True
        elif self.pasos >= self.max_pasos:
            self.estrellado = True

        self.posicion = (self.x, self.y)

    def aptitud(self) -> float:
        """Calcula la aptitud del episodio según aterrizaje, límites o aproximación.

        Reglas de puntuación:
            - Si aterrizó: ``1000.0 - 4.0 * distancia_final - 25.0 *
              velocidad_impacto - 300.0 * angulo_final``. Los pesos penalizan
              desvío horizontal (4/m), rapidez de impacto (25 por m/s) e
              inclinación (300/rad), de modo que un aterrizaje suave, centrado
              y vertical ronda 1000 puntos (puede resultar negativo en impactos
              duros o lejanos). En el nivel torre la distancia se mide desde
              el centro de la torre, con la misma fórmula.
            - Si se estrelló por salir de los límites laterales o, en el nivel
              torre, por tocar el suelo fuera de la torre: ``-100.0``.
            - Si aún no tocó el suelo (ni aterrizó ni salió de límites):
              shaping de aproximación ``100.0 * max(0.0, 1.0 - y /
              ALTURA_INICIAL) - 0.5 * abs(x - X_PLATAFORMA)``, que recompensa
              descender cerca de la plataforma para evitar empates a cero en
              las primeras generaciones.

        Returns:
            Valor flotante de aptitud (mayor es mejor; puede ser negativo).
        """
        if self.aterrizado:
            dist = (
                self.distancia_final
                if self.distancia_final is not None
                else abs(self.x - self.X_PLATAFORMA)
            )
            vel = (
                self.velocidad_impacto
                if self.velocidad_impacto is not None
                else abs(self.vy)
            )
            ang = (
                self.angulo_final
                if self.angulo_final is not None
                else abs(self.angulo)
            )
            return float(1000.0 - 4.0 * dist - 25.0 * vel - 300.0 * ang)

        if self._fuera_de_limites or self._suelo_fuera_torre:
            return -100.0

        return float(
            100.0 * max(0.0, 1.0 - self.y / self.ALTURA_INICIAL)
            - 0.5 * abs(self.x - self.X_PLATAFORMA)
        )

    def terminado(self) -> bool:
        """Indica si el episodio finalizó por aterrizaje, choque o límite.

        Returns:
            ``True`` si el cohete aterrizó, se estrelló o agotó ``max_pasos``.
        """
        return bool(
            self.aterrizado or self.estrellado or self.pasos >= self.max_pasos
        )

    def telemetria(self) -> dict[str, Any]:
        """Devuelve métricas resumidas del episodio de aterrizaje.

        Claves incluidas:
            - ``aptitud`` (float): aptitud final del episodio.
            - ``v_max`` (float): rapidez máxima ``sqrt(vx^2 + vy^2)``.
            - ``t_aceleracion`` (None): no aplica a aterrizaje vertical.
            - ``t_frenada`` (None): no aplica a aterrizaje vertical.
            - ``progreso`` (float): descenso normalizado en ``[0, 1]`` (``1.0``
              si aterrizó).
            - ``pasos`` (int): cantidad de pasos simulados.
            - ``aterrizado`` (bool): ``True`` si tocó el suelo, en cualquier
              punto y orientación (la aptitud penaliza distancia a la
              plataforma, velocidad de impacto y ángulo). En el nivel torre
              solo es ``True`` si tocó la cara superior de la torre.
            - ``velocidad_impacto`` (float | None): ``|vy|`` al tocar suelo.
            - ``angulo_final`` (float | None): ``|angulo|`` al tocar suelo.
            - ``distancia_final`` (float | None): ``|x - X_PLATAFORMA|`` final.
            - ``combustible_restante`` (float): combustible disponible al fin.
            - ``nivel`` (str): nivel del entorno (``"base"``, ``"torre"``,
              ``"invertido"`` o ``"viento"``).
            - ``viento`` (float): aceleración lateral aplicada (m/s^2).
            - ``aterrizado_en_torre`` (bool): ``True`` solo si el aterrizaje
              fue sobre la torre del nivel 2.

        Returns:
            Diccionario de telemetría del episodio.
        """
        progreso = (
            1.0
            if self.aterrizado
            else float(np.clip(1.0 - self.y / self.ALTURA_INICIAL, 0.0, 1.0))
        )
        return {
            "aptitud": self.aptitud(),
            "v_max": float(self.v_max),
            "t_aceleracion": None,
            "t_frenada": None,
            "progreso": progreso,
            "pasos": int(self.pasos),
            "aterrizado": bool(self.aterrizado),
            "velocidad_impacto": (
                float(self.velocidad_impacto)
                if self.velocidad_impacto is not None
                else None
            ),
            "angulo_final": (
                float(self.angulo_final)
                if self.angulo_final is not None
                else None
            ),
            "distancia_final": (
                float(self.distancia_final)
                if self.distancia_final is not None
                else None
            ),
            "combustible_restante": float(self.combustible),
            "nivel": str(self.nivel),
            "viento": float(self.viento_lateral),
            "aterrizado_en_torre": bool(self._aterrizado_en_torre),
        }
