"""Carrera de N neuro-autos con colisiones entre autos (OBB vs OBB).

Una carrera avanza N ambientes ``Coches`` independientes (uno por genoma) un
paso ``DT`` cada vez y resuelve las colisiones por pares con el SAT del
módulo :mod:`neuro_engine.colisiones`.

Reglas de choque entre autos (decisión de Francisco 2026-11-30 00:38):
    - Si dos OBB se solapan, AMBOS pierden la mitad de la velocidad
      (``v *= 0.5``) y se cuenta un choque por auto (``n_choques``).
    - No hay corrección posicional: los autos se atraviesan (la física es
      cinemática, sin impulso); la penalización en aptitud y la pérdida de
      velocidad son el coste del choque.
    - Un contacto continuo cuenta como UN solo choque: mientras dos autos
      sigan solapados no se vuelve a penalizar; si se separan y vuelven a
      chocar, cuenta de nuevo. Así ``n_choques`` cuenta eventos, no pasos.

Parrilla de salida: los autos arrancan escalonados en dos columnas
hacia atrás desde ``s = 0`` (estilo F1) para no empezar solapados —
todos los ``Coches`` resetean en ``s = 0`` y sin escalonar chocarían en
el primer paso. Filas cada 8 m (más que el largo del auto, 5.6 m) y
columnas a ±2.2 m de lateral (separación 4.4 m, más que el ancho, 2.0 m).
"""

import numpy as np

from .ambientes.coches import ALCANCE_TRAFICO, Coches
from .clima import vector_viento_base
from .clima_pistas import muestra_clima
from .colisiones import ANCHO_AUTO, LARGO_AUTO, obb_vs_obb
from .flota import Flota
from .hiperparametros import ENGINE_DEFECTO, HiperparametrosPits
from .pista import Pista
from .viento import CampoViento

# Separación longitudinal entre filas de la parrilla (m) y desplazamiento
# lateral de cada columna respecto a la línea central (m).
ESPACIADO_PARILLA: float = 8.0
LATERAL_PARILLA: float = 2.2


class Carrera:
    """Carrera de N autos con genomas dados, con colisiones entre autos.

    Attributes:
        coches: Lista de ambientes ``Coches`` (uno por genoma).
        genomas: Lista de genomas (arreglos ``float64``) en el mismo orden.
        observaciones: Últimas observaciones (una por auto).
        salidas: Últimas salidas de red (una por auto).
        paso_num: Pasos de carrera ejecutados.
        adelantamientos: Mejoras de puesto acumuladas por auto.
        tiempos_vuelta: Duraciones en segundos por auto, en orden de cruce.
    """

    def __init__(
        self,
        pista: Pista,
        genomas,
        max_pasos: int = 1500,
        semilla: int = 42,
        viento: CampoViento | None = None,
        semilla_viento: int | None = None,
        clima: dict | None = None,
        clave_clima: str | None = None,
        semilla_clima: int | None = None,
        legacy: bool = False,
        usar_flota: bool = False,
        pits_activo: bool = True,
        colisiones: bool = True,
        *,
        n_oculta: int = ENGINE_DEFECTO.n_oculta,
        coef_a: float = ENGINE_DEFECTO.coef_a,
        coef_b: float = ENGINE_DEFECTO.coef_b,
        coef_c: float = ENGINE_DEFECTO.coef_c,
        coef_d: float = ENGINE_DEFECTO.coef_d,
        bonus_vuelta: float = ENGINE_DEFECTO.bonus_vuelta,
        pits: dict | None = None,
        pits_por_auto: list[dict] | None = None,
        **ajustes_coches,
    ) -> None:
        """Crea la carrera y coloca los autos en parrilla.

        Args:
            n_oculta: Neuronas de la capa oculta de cada coche.
            coef_a: Peso del progreso.
            coef_b: Puntos por adelantamiento.
            coef_c: Puntos por ganar el heat.
            coef_d: Puntos que se descuentan por choque.
            bonus_vuelta: Puntos por vuelta completada.
            pits: Estrategia común del muro.
            pits_por_auto: Ajustes de pits por genoma, en orden de parrilla.
                Se aplican sobre la estrategia común y los ajustes directos.
                Con None se conserva la configuración común.
            ajustes_coches: Opciones adicionales de Coches, incluidos umbrales.
            pista: Circuito cerrado sobre el cual corren los autos.
            genomas: Un genoma por auto. Se infiere el número de salidas de
                su longitud. Se puede indicar n_salidas en ajustes_coches.
                Los lotes homogéneos comparten una sola configuración de red.
            max_pasos: Límite de pasos por episodio de cada auto.
            semilla: Semilla de los resets (misma para todos los autos;
                la carrera es determinista dados los genomas).
            viento: Campo de viento compartido por todos los autos
                (mismo campo, mismo instante por paso de carrera).
            semilla_viento: Semilla para crear el campo de viento si no
                se pasa ``viento`` explícito.
            clima: Dict de clima como el de ``muestra_clima``; se pasa a
                cada auto (mismo clima para todos). Si no hay ``viento``
                explícito y el clima trae magnitud + dirección, el campo
                de viento compartido se construye desde el clima.
            clave_clima: Clave de pista para muestrear el clima con
                ``muestra_clima``; solo se usa si no se pasa ``clima``.
            semilla_clima: Semilla para ``muestra_clima`` (si se pasa
                ``clave_clima``) y para el campo de viento derivado del
                clima; por defecto 42.
            legacy: Si es ``True`` los autos usan observación v1
                (8→6→2, 68 parámetros, sin reversa ni viento).
            pits_activo: Activa el servicio de boxes y el daño.
            colisiones: Activa los contactos entre autos. False usa fantasmas.
            usar_flota: Si es ``True`` cada paso se calcula por lotes
                con ``flota`` (Numba, ``prange`` sobre los autos) en
                lugar de auto por auto en Python; los choques entre autos
                se resuelven igual después del paso. El camino escalar
                queda como referencia/fallback.
        """
        if legacy:
            # Como Coches con legacy=True: sin viento ni clima en la
            # carrera ni en los autos (antes quedaban poblados en
            # carrera.clima/carrera.viento aunque cada Coches los anulara).
            clima = None
            clave_clima = None
            semilla_clima = None
            viento = None
            semilla_viento = None
        self.pista: Pista = pista
        # Clima: el dict explícito manda; si solo hay clave se muestrea
        # una vez para toda la carrera (mismo clima para todos los autos).
        if clima is None and clave_clima is not None:
            clima = muestra_clima(
                str(clave_clima),
                int(semilla_clima) if semilla_clima is not None else 42,
            )
        self.clima: dict | None = dict(clima) if clima is not None else None
        # Precedencia del viento, igual que en Coches: un campo explícito
        # manda; si no, el viento del clima (con semilla_clima, o
        # semilla_viento si no hay semilla_clima); solo sin clima se crea
        # el campo desde semilla_viento.
        if viento is None and clima is not None:
            viento_m_s = clima.get("viento_m_s")
            viento_dir = clima.get("viento_direccion_grados")
            if viento_m_s is not None and viento_dir is not None:
                if semilla_clima is not None:
                    semilla_campo = int(semilla_clima)
                elif semilla_viento is not None:
                    semilla_campo = int(semilla_viento)
                else:
                    semilla_campo = 42
                viento = CampoViento(
                    semilla_campo,
                    base=vector_viento_base(
                        float(viento_m_s), float(viento_dir)
                    ),
                )
        if viento is None and semilla_viento is not None:
            viento = CampoViento(int(semilla_viento))
        self.viento: CampoViento | None = viento
        self.max_pasos: int = int(max_pasos)
        # Cada auto recibe su índice como base de semilla de ruido: todos
        # resetean con la misma semilla de episodio, pero el ruido de los
        # rayos es distinto por auto.
        opciones = {**(pits or {}), **ajustes_coches}
        if pits_por_auto is not None:
            genomas = list(genomas)
            if len(pits_por_auto) != len(genomas):
                raise ValueError("pits_por_auto requiere una estrategia por genoma.")
            for estrategia in pits_por_auto:
                HiperparametrosPits(**estrategia)
        if legacy:
            n_entradas = 8
        else:
            combustible = opciones.get("combustible_en_obs", True)
            n_entradas = (
                8 + 2 * bool(opciones.get("viento_en_obs", True))
                + bool(combustible)
                + 2 * bool(combustible and opciones.get("trafico_en_obs", True))
            )
        longitud_tres = (n_entradas + 1) * n_oculta + 3 * (n_oculta + 1)
        self.coches: list[Coches] = [
            Coches(
                pista=pista,
                max_pasos=max_pasos,
                viento=viento,
                legacy=legacy,
                clima=clima,
                pits_activo=pits_activo,
                semilla_ruido=i,
                n_oculta=n_oculta, coef_a=coef_a, coef_b=coef_b,
                coef_c=coef_c, coef_d=coef_d, bonus_vuelta=bonus_vuelta,
                **{"n_salidas": 3 if np.size(g) == longitud_tres else 2, **opciones,
                   **(pits_por_auto[i] if pits_por_auto is not None else {})},
            )
            for i, g in enumerate(genomas)
        ]
        self.genomas: list[np.ndarray] = [
            c.adaptar_genoma(g) for c, g in zip(self.coches, genomas)
        ]
        self.colisiones = bool(colisiones)
        self.adelantamientos = [0] * len(self.coches)
        self.paso_num: int = 0
        self.tiempos_vuelta: list[list[float]] = [[] for _ in self.coches]
        self._paso_ultima_vuelta = [0] * len(self.coches)
        self.usar_flota: bool = (
            bool(usar_flota)
            and len({c.n_salidas for c in self.coches}) == 1
            # La flota toma todos los parámetros de pits de una sola
            # plantilla: con estrategias distintas por auto, escalar.
            and (pits_por_auto is None or len({
                (c.pit_umbral_desgaste, c.pit_consumo_vuelta,
                 c.pit_margen_combustible, c.d_umbral_parada,
                 c.pit_ventana_decision, c.gas_objetivo_frac,
                 c.cambio_ruedas, c.reparar_en_parada, c.pit_caudal,
                 c.pit_tiempo_llantas, c.k_rep, c.compuesto_inicial,
                 c.plan_compuestos)
                for c in self.coches
            }) == 1)
        )
        # Flota perezosa para el camino por lotes (se construye en el
        # primer paso_lote desde el estado actual de los coches).
        self._flota: Flota | None = None
        # Pares (i, j) con OBB solapados en el paso anterior (anti-reconteo).
        self._en_contacto: set[tuple[int, int]] = set()

        for i, coche in enumerate(self.coches):
            coche.reset(seed=semilla)
            fila, lado = divmod(i, 2)
            # Parrilla hacia ATRAS desde la linea (s <= 0): escalonar
            # hacia adelante regalaba hasta 72 m y metia a los ultimos
            # dentro de la curva 1. El cruce de la linea al arrancar no
            # cuenta como vuelta (Coches.paso exige s_total > L/2).
            coche.colocar_en(
                -fila * ESPACIADO_PARILLA,
                LATERAL_PARILLA if lado == 0 else -LATERAL_PARILLA,
            )

        self._actualizar_trafico()
        self._puestos = self._puestos_en_pista()
        self.observaciones: list[np.ndarray] = [
            c.observacion() for c in self.coches
        ]
        self.salidas: list[np.ndarray] = [
            c.red.forward(g, o)
            for c, g, o in zip(self.coches, self.genomas, self.observaciones)
        ]

    def _actualizar_trafico(self) -> None:
        """Comparte un snapshot de rivales antes de que avance cualquier coche."""
        estados = [
            (c._s_ultimo, c.v, not (c.terminado() or c.en_pits or c.en_parada))
            for c in self.coches
        ]
        for i, coche in enumerate(self.coches):
            coche.otros = estados[:i] + estados[i + 1:]

    def _puestos_en_pista(self) -> dict[int, int]:
        """Devuelve el puesto por índice de cada coche activo en pista."""
        activos = (
            i for i in self.ranking()
            if not (self.coches[i].terminado() or self.coches[i].en_pits
                    or self.coches[i].en_parada)
        )
        return {i: puesto for puesto, i in enumerate(activos)}

    def _cerrar_paso(self) -> None:
        """Actualiza contactos, puestos y duraciones de vuelta. Devuelve None."""
        if self.colisiones:
            self._resolver_choques()
        puestos = self._puestos_en_pista()
        for i, puesto in puestos.items():
            if puesto < self._puestos.get(i, puesto):
                self.adelantamientos[i] += 1
        self._puestos = puestos
        self.paso_num += 1
        for i, coche in enumerate(self.coches):
            tiempos = self.tiempos_vuelta[i]
            if coche.vueltas > len(tiempos):
                pasos_vuelta = self.paso_num - self._paso_ultima_vuelta[i]
                tiempos.append(pasos_vuelta * coche.DT)
                self._paso_ultima_vuelta[i] = self.paso_num

    def paso(self) -> None:
        """Avanza un paso DT con un snapshot común de tráfico y actualiza la carrera."""
        if self.usar_flota:
            self.paso_lote()
            return
        self._actualizar_trafico()
        for i, coche in enumerate(self.coches):
            if coche.terminado():
                continue
            obs = coche.observacion()
            salida = coche.red.forward(self.genomas[i], obs)
            coche.paso(coche.accion_desde_salida(salida))
            self.observaciones[i] = obs
            self.salidas[i] = salida
        self._cerrar_paso()

    def paso_lote(self) -> None:
        """Avanza un paso DT por lotes (Numba) y resuelve los choques.

        Sincroniza el estado de los ``Coches`` a la flota, calcula el paso
        con ``paso_flota_jit`` (``prange`` sobre los autos), sincroniza de
        vuelta y actualiza contactos y posiciones. La red usa el tráfico
        del estado sincronizado al inicio del paso. Los autos
        ya terminados se saltan dentro del kernel, igual que en ``paso``.
        """
        if self._flota is None:
            self._flota = Flota.desde_coches(
                self.coches,
                self.genomas,
                observaciones=self.observaciones,
                salidas=self.salidas,
            )
        else:
            # La flota es dueña del estado; entre pasos Python solo muta
            # v, n_choques, dano, combustible y retirado (choques entre
            # autos): sincronización ligera.
            self._flota.sincronizar_desde_coches(self.coches, solo_choques=True)
        self._actualizar_trafico()
        trafico = np.empty((len(self.coches), 3), dtype=np.float64)
        for i, coche in enumerate(self.coches):
            adelante, atras, velocidad = coche._trafico()
            trafico[i] = (
                min(adelante / ALCANCE_TRAFICO, 1.0),
                min(atras / ALCANCE_TRAFICO, 1.0),
                adelante < 10.0 and velocidad > 0.5,
            )
        self._flota.paso(trafico)
        self._flota.sincronizar_a_coches(self.coches)
        self._actualizar_trafico()
        self.observaciones = [
            np.array(
                self._flota.obs_out[i, : self.coches[i].n_entradas],
                dtype=np.float64,
                copy=True,
            )
            for i in range(len(self.coches))
        ]
        self.salidas = [
            np.array(self._flota.salida_out[i], dtype=np.float64, copy=True)
            for i in range(len(self.coches))
        ]
        self._cerrar_paso()

    def _resolver_choques(self) -> None:
        """Resuelve los choques OBB entre los autos activos de esta carrera.

        El escalar y la flota comparten este resolver. Los autos en parada
        comparten una posición de box y su solape es artificial. En el heat
        de 19 hubo 10 contactos nuevos con un auto en parada y 13 en el
        carril. El carril conserva los contactos entre autos que circulan.

        Devuelve None y actualiza las velocidades, los contadores de
        choques, el daño y los pares en contacto de la carrera.
        """
        activos = [
            i for i, c in enumerate(self.coches)
            if not c.terminado() and not c.en_parada
        ]
        contacto_ahora: set[tuple[int, int]] = set()
        for a in range(len(activos)):
            for b in range(a + 1, len(activos)):
                i, j = activos[a], activos[b]
                ci, cj = self.coches[i], self.coches[j]
                if obb_vs_obb(
                    ci.x, ci.y, ci.rumbo,
                    cj.x, cj.y, cj.rumbo,
                    LARGO_AUTO, ANCHO_AUTO, LARGO_AUTO, ANCHO_AUTO,
                ):
                    contacto_ahora.add((i, j))
                    if (i, j) not in self._en_contacto:
                        ci.registrar_choque_entre_autos()
                        cj.registrar_choque_entre_autos()
        self._en_contacto = contacto_ahora

    def terminada(self) -> bool:
        """Indica si todos los autos terminaron o se agotaron los pasos."""
        return bool(
            self.paso_num >= self.max_pasos
            or all(c.terminado() for c in self.coches)
        )

    @property
    def lider(self) -> Coches:
        """Auto con mayor progreso ``s_total`` (desempate por orden)."""
        return max(self.coches, key=lambda c: c.s_total)

    def ranking(self) -> list[int]:
        """Índices de autos ordenados por ``s_total`` descendente."""
        return sorted(
            range(len(self.coches)),
            key=lambda i: self.coches[i].s_total,
            reverse=True,
        )

    def ultima_vuelta(self, i: int) -> float | None:
        """Devuelve la última duración en segundos del auto i, o None sin vueltas."""
        tiempos = self.tiempos_vuelta[i]
        return tiempos[-1] if tiempos else None

    def mejor_vuelta(self, i: int) -> float | None:
        """Devuelve la menor duración en segundos del auto i, o None sin vueltas."""
        return min(self.tiempos_vuelta[i], default=None)

    def mejor_vuelta_carrera(self) -> tuple[float, int] | None:
        """Devuelve (segundos, índice) de la mejor vuelta, o None sin cruces.

        En un empate se devuelve el auto con menor índice de parrilla.
        """
        return min(
            ((tiempo, i) for i in range(len(self.coches))
             if (tiempo := self.mejor_vuelta(i)) is not None),
            default=None,
        )

    def gaps(self) -> list[tuple[float | None, float | None]]:
        """Devuelve los gaps en segundos por índice de auto, en orden de parrilla.

        Cada par indica la distancia al auto de adelante y al líder dividida
        por la rapidez propia, con un mínimo de 2 m/s. El líder recibe dos None.
        """
        orden = self.ranking()
        gaps = [(None, None)] * len(orden)
        if orden:
            s_lider = self.coches[orden[0]].s_total
            for anterior, i in zip(orden, orden[1:]):
                coche = self.coches[i]
                rapidez = max(coche.v, 2.0)
                gaps[i] = (
                    (self.coches[anterior].s_total - coche.s_total) / rapidez,
                    (s_lider - coche.s_total) / rapidez,
                )
        return gaps
