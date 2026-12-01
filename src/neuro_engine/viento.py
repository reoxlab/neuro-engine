"""Campo de viento determinista para el ambiente de coches.

El viento es un campo vectorial que depende de la posición y del tiempo:

    W(x, y, t) = W_base + Σᵢ Aᵢ · sin(kxᵢ·x + kyᵢ·y − ωᵢ·t + φᵢ) · uᵢ

donde ``W_base`` es un viento base uniforme, cada ráfaga ``i`` tiene
amplitud ``Aᵢ``, número de onda ``(kxᵢ, kyᵢ)``, frecuencia angular ``ωᵢ``,
fase ``φᵢ`` y dirección unitaria ``uᵢ`` (ángulo propio). Todos los
parámetros se generan con un PRNG con semilla (``numpy default_rng``):
misma semilla → mismo campo exacto; semilla distinta → condiciones
distintas. Para entrenar se varían las semillas; para competir se usan
semillas fijas y publicadas.

Atenuación en el túnel de Mónaco: dentro del intervalo de longitud de
arco del túnel el viento se multiplica por ``factor_tunel`` (0.15 por
defecto: el túnel protege del viento, no lo elimina del todo). El
intervalo se fija con :meth:`CampoViento.fijar_tunel`; sin fijarlo no
hay atenuación en ningún sitio.
"""

import math

import numpy as np

N_RAFAGAS_DEFECTO: int = 3
FACTOR_TUNEL_DEFECTO: float = 0.15


class CampoViento:
    """Campo vectorial de viento W(x, y, t) determinista por semilla.

    Attributes:
        semilla: Semilla entera que genera todos los parámetros.
        base: Vector ``(2,)`` del viento base uniforme en m/s.
        amplitudes: Amplitudes ``Aᵢ`` de las ráfagas en m/s.
        kx: Componentes x de los números de onda en 1/m.
        ky: Componentes y de los números de onda en 1/m.
        omegas: Frecuencias angulares ``ωᵢ`` de las ráfagas en rad/s.
        fases: Fases ``φᵢ`` de las ráfagas en radianes.
        direcciones: Ángulos (rad) de las direcciones unitarias ``uᵢ``.
        factor_tunel: Factor multiplicativo dentro del túnel.
        tunel_s: Intervalo ``(s_ini, s_fin)`` del túnel en metros, o
            ``None`` si no se fijó atenuación.
    """

    def __init__(
        self,
        semilla: int,
        base: tuple[float, float] | None = None,
        rafagas: list[tuple[float, float, float, float, float, float]] | None = None,
        n_rafagas: int = N_RAFAGAS_DEFECTO,
        base_magnitud: tuple[float, float] = (0.5, 3.0),
        amplitud: tuple[float, float] = (0.5, 2.0),
        numero_onda: tuple[float, float] = (0.01, 0.05),
        omega: tuple[float, float] = (0.05, 0.5),
        factor_tunel: float = FACTOR_TUNEL_DEFECTO,
        tunel_s: tuple[float, float] | None = None,
    ) -> None:
        """Genera los parámetros del campo a partir de la semilla.

        Args:
            semilla: Semilla entera del PRNG (``default_rng``).
            base: Vector ``(wx, wy)`` explícito en m/s; si es ``None`` se
                sortea magnitud uniforme en ``base_magnitud`` y dirección
                uniforme en ``[0, 2π)``.
            rafagas: Lista explícita de ráfagas como tuplas
                ``(A, kx, ky, omega, phi, direccion_rad)``; si es ``None``
                se sortean ``n_rafagas`` ráfagas con amplitud uniforme en
                ``amplitud``, ``kx``/``ky`` uniformes en
                ``±numero_onda``, ``omega`` uniforme en ``omega`` y fase
                y dirección uniformes en ``[0, 2π)``.
            n_rafagas: Número de ráfagas a sortear (solo si ``rafagas``
                es ``None``).
            base_magnitud: Rango ``(min, max)`` de la magnitud del viento
                base en m/s.
            amplitud: Rango ``(min, max)`` de la amplitud de cada ráfaga.
            numero_onda: Rango ``(min, max)`` del módulo de ``kx``/``ky``.
            omega: Rango ``(min, max)`` de la frecuencia angular.
            factor_tunel: Factor multiplicativo del viento dentro del
                túnel (0 = sin viento, 1 = sin atenuación).
            tunel_s: Intervalo ``(s_ini, s_fin)`` del túnel en metros.
        """
        self.semilla: int = int(semilla)
        self.factor_tunel: float = float(factor_tunel)
        self.tunel_s: tuple[float, float] | None = (
            (float(tunel_s[0]), float(tunel_s[1])) if tunel_s is not None else None
        )

        rng = np.random.default_rng(self.semilla)

        if base is None:
            magnitud = float(rng.uniform(base_magnitud[0], base_magnitud[1]))
            direccion = float(rng.uniform(0.0, 2.0 * math.pi))
            self.base: np.ndarray = np.array(
                [magnitud * math.cos(direccion), magnitud * math.sin(direccion)],
                dtype=np.float64,
            )
        else:
            self.base = np.array([float(base[0]), float(base[1])], dtype=np.float64)

        if rafagas is None:
            n = int(n_rafagas)
            self.amplitudes = rng.uniform(amplitud[0], amplitud[1], size=n)
            self.kx = rng.uniform(-numero_onda[1], numero_onda[1], size=n)
            # Evita números de onda casi nulos (ráfaga espacialmente plana).
            self.kx = np.where(
                np.abs(self.kx) < numero_onda[0],
                np.sign(self.kx + 1e-9) * numero_onda[0],
                self.kx,
            )
            self.ky = rng.uniform(-numero_onda[1], numero_onda[1], size=n)
            self.ky = np.where(
                np.abs(self.ky) < numero_onda[0],
                np.sign(self.ky + 1e-9) * numero_onda[0],
                self.ky,
            )
            self.omegas = rng.uniform(omega[0], omega[1], size=n)
            self.fases = rng.uniform(0.0, 2.0 * math.pi, size=n)
            self.direcciones = rng.uniform(0.0, 2.0 * math.pi, size=n)
        else:
            arr = np.asarray(rafagas, dtype=np.float64)
            if arr.size == 0:
                self.amplitudes = np.empty(0, dtype=np.float64)
                self.kx = np.empty(0, dtype=np.float64)
                self.ky = np.empty(0, dtype=np.float64)
                self.omegas = np.empty(0, dtype=np.float64)
                self.fases = np.empty(0, dtype=np.float64)
                self.direcciones = np.empty(0, dtype=np.float64)
            else:
                arr = arr.reshape(-1, 6)
                self.amplitudes = arr[:, 0]
                self.kx = arr[:, 1]
                self.ky = arr[:, 2]
                self.omegas = arr[:, 3]
                self.fases = arr[:, 4]
                self.direcciones = arr[:, 5]

    def fijar_tunel(
        self, s_ini: float, s_fin: float, factor: float | None = None
    ) -> None:
        """Fija el intervalo de arco del túnel y su factor de atenuación.

        Args:
            s_ini: Longitud de arco de inicio del túnel en metros.
            s_fin: Longitud de arco de fin del túnel en metros.
            factor: Factor multiplicativo dentro del túnel; si es ``None``
                se conserva el actual.
        """
        self.tunel_s = (float(s_ini), float(s_fin))
        if factor is not None:
            self.factor_tunel = float(factor)

    def copiar(self) -> "CampoViento":
        """Copia independiente del campo.

        Para fijar el túnel sin mutar la instancia original (p. ej. al
        reutilizar el mismo campo en otra pista). Los arreglos se copian;
        los escalares y tuplas se comparten (inmutables).
        """
        nuevo = object.__new__(CampoViento)
        for clave, valor in self.__dict__.items():
            nuevo.__dict__[clave] = (
                np.array(valor, dtype=np.float64, copy=True)
                if isinstance(valor, np.ndarray)
                else valor
            )
        return nuevo

    def factor_en(self, s: float) -> float:
        """Factor de atenuación del viento en la longitud de arco ``s``.

        Returns:
            ``factor_tunel`` si ``s`` cae dentro del intervalo fijado,
            ``1.0`` en cualquier otro caso (o si no hay túnel fijado).
        """
        if self.tunel_s is None:
            return 1.0
        s_ini, s_fin = self.tunel_s
        return self.factor_tunel if s_ini <= float(s) < s_fin else 1.0

    def viento_en(self, x: float, y: float, t: float) -> np.ndarray:
        """Viento ``(wx, wy)`` en m/s en la posición y el instante dados.

        Args:
            x: Coordenada x en metros.
            y: Coordenada y en metros.
            t: Tiempo en segundos.

        Returns:
            Arreglo ``float64`` de forma ``(2,)`` con el viento sin
            atenuar por túnel (ver :meth:`viento_en_con_s`).
        """
        wx = float(self.base[0])
        wy = float(self.base[1])
        for i in range(self.amplitudes.shape[0]):
            fase = (
                float(self.kx[i]) * float(x)
                + float(self.ky[i]) * float(y)
                - float(self.omegas[i]) * float(t)
                + float(self.fases[i])
            )
            aporte = float(self.amplitudes[i]) * math.sin(fase)
            ang = float(self.direcciones[i])
            wx += aporte * math.cos(ang)
            wy += aporte * math.sin(ang)
        return np.array([wx, wy], dtype=np.float64)

    def viento_en_con_s(self, x: float, y: float, t: float, s: float) -> np.ndarray:
        """Viento en ``(x, y, t)`` atenuado por el túnel según ``s``.

        Args:
            x: Coordenada x en metros.
            y: Coordenada y en metros.
            t: Tiempo en segundos.
            s: Longitud de arco del punto (para la atenuación del túnel).

        Returns:
            Arreglo ``float64`` de forma ``(2,)``.
        """
        return self.viento_en(x, y, t) * self.factor_en(s)

    def parametros(self) -> dict:
        """Devuelve los parámetros del campo como diccionario JSON-able."""
        return {
            "semilla": int(self.semilla),
            "base": [float(self.base[0]), float(self.base[1])],
            "amplitudes": [float(a) for a in self.amplitudes],
            "kx": [float(v) for v in self.kx],
            "ky": [float(v) for v in self.ky],
            "omegas": [float(v) for v in self.omegas],
            "fases": [float(v) for v in self.fases],
            "direcciones": [float(v) for v in self.direcciones],
            "factor_tunel": float(self.factor_tunel),
            "tunel_s": (
                [float(self.tunel_s[0]), float(self.tunel_s[1])]
                if self.tunel_s is not None
                else None
            ),
        }
