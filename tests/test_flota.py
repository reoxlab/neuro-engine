"""Pruebas del camino por lotes (flota) contra el camino escalar.

Equivalencia batch/escalar, determinismo 1 vs N hilos y efecto del clima
en ambos caminos. Los kernels comparan bit a bit en la misma máquina
(los dos caminos ejecutan la misma aritmética en el mismo orden por auto),
así que las aptitudes se exigen exactas y la telemetría con 1e-9.
"""

import json
import tempfile
import unittest

import numpy as np
from numba import set_num_threads

from neuro_engine.ambientes.coches import Coches
from neuro_engine.carrera import Carrera
from neuro_engine.clima import factor_mu_clima
from neuro_engine.entrenar import entrenar, main as entrenar_main
from neuro_engine.evolucion import ConfigEvolucion
from neuro_engine.flota import (
    Flota,
    _PENALIZACION_CHOQUE,
    evaluar_poblacion_lote,
    rayos_lote_jit,
    viento_lote_jit,
)
from neuro_engine.pista import Pista, pista_por_defecto
from neuro_engine.rayos import rayos_distancia
from neuro_engine.registro_pistas import pista_por_nombre

#: Clima con lluvia + nieve + viento (cubre ruido, visibilidad y μ).
CLIMA_LLUVIA_NIEVE = {
    "precipitacion_mm_h": 5.0,
    "nieve_mm_h": 2.0,
    "viento_m_s": 8.0,
    "viento_direccion_grados": 135.0,
}


def _plantilla_monaco_clima():
    """Coches Mónaco con clima de lluvia/nieve (factor μ < 1)."""
    return Coches(
        pista=pista_por_nombre("monaco"),
        clima=dict(CLIMA_LLUVIA_NIEVE),
    )


def _poblacion(rng, n, n_param=105):
    """Devuelve n genomas aleatorios de n_param pesos usando el generador rng."""
    return rng.normal(0.0, 0.7, size=(n, n_param))


def _episodios_escalares(plantilla_fn, poblacion, semillas):
    """Aptitudes y telemetrías escalares, un Coches nuevo por individuo."""
    aptitudes = []
    telemetrias = []
    for genoma, semilla in zip(poblacion, semillas):
        amb = plantilla_fn()
        res = amb.ejecutar_episodio(genoma, seed=int(semilla))
        aptitudes.append(res["aptitud"])
        telemetrias.append(res["telemetria"])
    return np.array(aptitudes, dtype=np.float64), telemetrias


def _assert_telemetrias_casi_iguales(test, esc, lote):
    """Telemetría escalar vs lote: mismos valores (1e-9) y mismos None."""
    test.assertEqual(set(esc.keys()), set(lote.keys()))
    for clave, val_esc in esc.items():
        val_lote = lote[clave]
        if val_esc is None or val_lote is None:
            test.assertIsNone(val_lote, clave)
            test.assertIsNone(val_esc, clave)
        elif isinstance(val_esc, bool):
            test.assertEqual(val_lote, val_esc, clave)
        elif isinstance(val_esc, int):
            test.assertEqual(val_lote, val_esc, clave)
        else:
            test.assertAlmostEqual(val_lote, val_esc, places=9, msg=clave)


class TestRayosLote(unittest.TestCase):
    """rayos_lote_jit (sphere tracing) equivale a rayos_distancia por auto."""

    def test_rayos_lote_equivale_escalar(self):
        """7 rayos × 652 segmentos en Mónaco, varias posiciones y rumbos.

        Con la verificación local del impacto el sphere tracing es exacto
        a efectos prácticos (máxima discrepancia 7.6e-13 m, < 1e-9, en
        252000 rayos medidos en las 24 pistas F1; reproducible:
        tests/medir_252000_rayos.py); los rayos que caen al fallback
        directo también son exactos. La comparación admite 1e-9 porque
        el kernel por lotes integra en línea el mismo código dentro de
        un ``prange`` y la aritmética de la SDF difiere en el último
        bit (3.6e-15 medido) frente al escalar: el camino por lotes NO
        se afirma bit-exacto frente al escalar.
        """
        pista = pista_por_nombre("monaco")
        amb = Coches(pista=pista)
        rng = np.random.default_rng(3)
        n = 5
        xs = rng.uniform(-50.0, 50.0, size=n)
        ys = rng.uniform(-50.0, 50.0, size=n)
        rumbos = rng.uniform(-np.pi, np.pi, size=n)
        distancias = np.zeros((n, 7), dtype=np.float64)
        pasos = np.zeros((n, 7), dtype=np.int64)
        fallbacks = np.zeros((n, 7), dtype=np.int64)
        rayos_lote_jit(
            xs, ys, rumbos, amb.angulos_rayos_rad,
            pista.centro, pista.sdf_margen,
            amb.segmentos_muro, amb.r_max, distancias, pasos, fallbacks,
        )
        for k in range(n):
            esperado = rayos_distancia(
                xs[k], ys[k], rumbos[k] + amb.angulos_rayos_rad,
                amb.segmentos_muro, amb.r_max,
            )
            np.testing.assert_allclose(distancias[k], esperado, rtol=0, atol=1e-9)

    def test_rayos_lote_equivale_directa_posiciones_realistas(self):
        """Lote vs directa en posiciones realistas (m4), semilla fija 7.

        El test anterior usa orígenes uniformes en un cuadrado 100x100 m,
        la mayoría fuera del tubo: casi todos caen al fallback directo
        y la comparación es trivialmente exacta. Aquí los orígenes están
        sobre la pista (s uniforme, lateral ±4.5 m, rumbo ±0.3 rad) y
        se comparan las distancias a 1e-9.
        """
        pista = pista_por_nombre("monaco")
        amb = Coches(pista=pista)
        rng = np.random.default_rng(7)
        n = 50
        xs = np.empty(n)
        ys = np.empty(n)
        rumbos = np.empty(n)
        for k in range(n):
            px, py, tang = pista.punto_en(
                float(rng.uniform(0.0, pista.longitud_total))
            )
            nx, ny = -np.sin(tang), np.cos(tang)
            lat = rng.uniform(-4.5, 4.5)
            xs[k] = px + lat * nx
            ys[k] = py + lat * ny
            rumbos[k] = tang + rng.uniform(-0.3, 0.3)
        distancias = np.zeros((n, 7), dtype=np.float64)
        pasos = np.zeros((n, 7), dtype=np.int64)
        fallbacks = np.zeros((n, 7), dtype=np.int64)
        rayos_lote_jit(
            xs, ys, rumbos, amb.angulos_rayos_rad,
            pista.centro, pista.sdf_margen,
            amb.segmentos_muro, amb.r_max, distancias, pasos, fallbacks,
        )
        for k in range(n):
            esperado = rayos_distancia(
                xs[k], ys[k], rumbos[k] + amb.angulos_rayos_rad,
                amb.segmentos_muro, amb.r_max,
            )
            np.testing.assert_allclose(distancias[k], esperado, rtol=0, atol=1e-9)
        self.assertLess(int(fallbacks.sum()), n * 7 * 0.01)
        self.assertGreater(int(pasos.sum()), 0)

    def test_rayos_lote_stats_en_pista(self):
        """En posiciones realistas los fallbacks son raros (<1%)."""
        pista = pista_por_nombre("monaco")
        amb = Coches(pista=pista)
        rng = np.random.default_rng(7)
        n = 50
        xs = np.empty(n)
        ys = np.empty(n)
        rumbos = np.empty(n)
        for k in range(n):
            px, py, tang = pista.punto_en(
                float(rng.uniform(0.0, pista.longitud_total))
            )
            nx, ny = -np.sin(tang), np.cos(tang)
            lat = rng.uniform(-4.5, 4.5)
            xs[k] = px + lat * nx
            ys[k] = py + lat * ny
            rumbos[k] = tang + rng.uniform(-0.3, 0.3)
        distancias = np.zeros((n, 7), dtype=np.float64)
        pasos = np.zeros((n, 7), dtype=np.int64)
        fallbacks = np.zeros((n, 7), dtype=np.int64)
        rayos_lote_jit(
            xs, ys, rumbos, amb.angulos_rayos_rad,
            pista.centro, pista.sdf_margen,
            amb.segmentos_muro, amb.r_max, distancias, pasos, fallbacks,
        )
        self.assertLess(int(fallbacks.sum()), n * 7 * 0.01)
        self.assertGreater(int(pasos.sum()), 0)


class TestVientoLote(unittest.TestCase):
    """viento_lote_jit equivale a CampoViento.viento_en_con_s por auto."""

    def test_viento_lote_equivale_escalar(self):
        """Con túnel de Mónaco: dentro se atenúa, fuera no."""
        amb = Coches(pista=pista_por_nombre("monaco"), semilla_viento=7)
        campo = amb.viento
        self.assertIsNotNone(campo.tunel_s)
        rng = np.random.default_rng(5)
        n = 6
        xs = rng.uniform(-50.0, 50.0, size=n)
        ys = rng.uniform(-50.0, 50.0, size=n)
        ts = rng.uniform(0.0, 10.0, size=n)
        # s dentro y fuera del túnel (331.31 -> 418.31).
        ss = np.array([0.0, 350.0, 400.0, 418.31, 500.0, 100.0])
        salida = np.zeros((n, 2), dtype=np.float64)
        viento_lote_jit(
            xs, ys, ts, ss,
            np.ascontiguousarray(campo.base, dtype=np.float64),
            np.ascontiguousarray(campo.amplitudes, dtype=np.float64),
            np.ascontiguousarray(campo.kx, dtype=np.float64),
            np.ascontiguousarray(campo.ky, dtype=np.float64),
            np.ascontiguousarray(campo.omegas, dtype=np.float64),
            np.ascontiguousarray(campo.fases, dtype=np.float64),
            np.ascontiguousarray(campo.direcciones, dtype=np.float64),
            float(campo.tunel_s[0]), float(campo.tunel_s[1]),
            float(campo.factor_tunel), 1, salida,
        )
        for k in range(n):
            esperado = campo.viento_en_con_s(xs[k], ys[k], ts[k], ss[k])
            np.testing.assert_allclose(salida[k], esperado, rtol=0, atol=0)


class TestFlotaEquivalencia(unittest.TestCase):
    """La flota reproduce el camino escalar episodio a episodio."""

    def test_evaluar_equivale_escalar_monaco_clima(self):
        """Mónaco + lluvia/nieve/viento: aptitud exacta, telemetría 1e-9."""
        rng = np.random.default_rng(7)
        poblacion = _poblacion(rng, 8)
        semillas = [42 + i for i in range(8)]
        plantilla = _plantilla_monaco_clima()
        apt_lote, tel_lote = evaluar_poblacion_lote(
            plantilla, poblacion, semillas
        )
        apt_esc, tel_esc = _episodios_escalares(
            _plantilla_monaco_clima, poblacion, semillas
        )
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)
        for tel_e, tel_l in zip(tel_esc, tel_lote):
            _assert_telemetrias_casi_iguales(self, tel_e, tel_l)

    def test_evaluar_equivale_escalar_seco_sin_viento(self):
        """Pista por defecto, sin viento ni clima: mismo resultado."""
        rng = np.random.default_rng(11)
        poblacion = _poblacion(rng, 6)
        semillas = [100 + i for i in range(6)]
        plantilla = Coches(pista=pista_por_defecto())
        apt_lote, tel_lote = evaluar_poblacion_lote(
            plantilla, poblacion, semillas
        )
        apt_esc, tel_esc = _episodios_escalares(
            lambda: Coches(pista=pista_por_defecto()), poblacion, semillas
        )
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)
        for tel_e, tel_l in zip(tel_esc, tel_lote):
            _assert_telemetrias_casi_iguales(self, tel_e, tel_l)

    def test_evaluar_genomas_legacy_68(self):
        """Genomas v1 (68) se expanden igual en ambos caminos."""
        rng = np.random.default_rng(13)
        poblacion = _poblacion(rng, 4, n_param=68)
        semillas = [7, 8, 9, 10]
        plantilla = Coches(pista=pista_por_defecto())
        apt_lote, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
        apt_esc, _ = _episodios_escalares(
            lambda: Coches(pista=pista_por_defecto()), poblacion, semillas
        )
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)

    def test_paso_flota_un_paso_equivale(self):
        """Comprueba estado, observación y tres salidas tras un paso. Devuelve None."""
        rng = np.random.default_rng(17)
        poblacion = _poblacion(rng, 4)
        plantilla = _plantilla_monaco_clima()
        flota = Flota(
            plantilla, poblacion,
            semillas_episodio=np.array([42, 43, 44, 45], dtype=np.int64),
            # Los escalares usan semilla_ruido=0 (defecto); la flota debe
            # usar la misma para que el ruido de lluvia coincida.
            semillas_ruido=np.zeros(4, dtype=np.int64),
        )
        escalares = [
            Coches(pista=pista_por_nombre("monaco"), clima=dict(CLIMA_LLUVIA_NIEVE))
            for _ in range(4)
        ]
        for c, semilla in zip(escalares, [42, 43, 44, 45]):
            c.reset(seed=semilla)
        # La flota nace en reset(); los escalares también: mismo estado.
        flota.paso()
        for k, c in enumerate(escalares):
            obs = c.observacion()
            salida = c.red.forward(poblacion[k], obs)
            c.paso(c.accion_desde_salida(salida))
            self.assertAlmostEqual(c.x, flota.x[k], places=9)
            self.assertAlmostEqual(c.y, flota.y[k], places=9)
            self.assertAlmostEqual(c.rumbo, flota.rumbo[k], places=9)
            self.assertAlmostEqual(c.v, flota.v[k], places=9)
            self.assertAlmostEqual(c.combustible, flota.combustible[k], places=9)
            self.assertAlmostEqual(c.desgaste, flota.desgaste[k], places=9)
            np.testing.assert_allclose(
                flota.obs_out[k, : c.n_entradas], obs, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                flota.salida_out[k], salida, rtol=0, atol=1e-12
            )

    def test_paridad_de_pedales_con_dano_y_reversa(self):
        """Compara quince pasos al frenar, retroceder y rodar en pista. Devuelve None."""
        coches = [Coches(pits_activo=False) for _ in range(3)]
        genomas = np.zeros((len(coches), coches[0].red.n_parametros))
        genomas[:, -2] = -1000.0  # Acelerador exactamente cero en float64.
        genomas[:, -1] = (0.0, 8.0, -1000.0)
        coches[0].v, coches[0].dano = 10.0, 0.3
        coches[2].v, coches[2].combustible = 6.0, 0.0
        flota = Flota.desde_coches(coches, genomas)
        for _ in range(15):
            flota.paso()
            for i, (coche, genoma) in enumerate(zip(coches, genomas)):
                salida = coche.red.forward(genoma, coche.observacion())
                coche.paso(coche.accion_desde_salida(salida))
                self.assertAlmostEqual(flota.v[i], coche.v, places=12)
                self.assertAlmostEqual(flota.combustible[i], coche.combustible, places=12)
                self.assertAlmostEqual(flota.desgaste[i], coche.desgaste, places=12)
        self.assertLess(coches[0].v, 10.0)
        self.assertLess(coches[1].v, 0.0)
        self.assertLess(coches[2].v, 6.0)

    def test_paridad_pedales_u_y_giro_en_reversa_varios_pasos(self):
        """Compara 20 pasos en x, y, rumbo y s_total con u>0 y giro en reversa.

        m5(d): un auto acelera a fondo con giro, otro gira en reversa tras
        frenar desde 2 m/s y un tercero frena a medio pedal con giro; los
        tres caminos coinciden a 1e-9 en posición, rumbo, progreso y velocidad.
        """
        coches = [Coches(pits_activo=False) for _ in range(3)]
        genomas = np.zeros((len(coches), coches[0].red.n_parametros))
        # Auto 0: acelerador a fondo con giro.
        genomas[0, -3] = 1.0
        genomas[0, -2] = 1000.0
        genomas[0, -1] = -1000.0
        # Auto 1: giro en reversa (freno casi a fondo, acelerador cero).
        # Parte de 2 m/s (el valor inicial del constructor) y frena hasta
        # engranar la marcha atrás, como dice el docstring.
        coches[1].v = 2.0
        genomas[1, -3] = 2.0
        genomas[1, -2] = -1000.0
        genomas[1, -1] = 8.0
        # Auto 2: freno parcial con giro desde 10 m/s.
        genomas[2, -3] = 0.5
        genomas[2, -2] = -1000.0
        genomas[2, -1] = 0.0
        coches[2].v = 10.0
        flota = Flota.desde_coches(coches, genomas)
        for _ in range(20):
            flota.paso()
            for i, (coche, genoma) in enumerate(zip(coches, genomas)):
                salida = coche.red.forward(genoma, coche.observacion())
                coche.paso(coche.accion_desde_salida(salida))
                self.assertAlmostEqual(flota.x[i], coche.x, places=9)
                self.assertAlmostEqual(flota.y[i], coche.y, places=9)
                self.assertAlmostEqual(flota.rumbo[i], coche.rumbo, places=9)
                self.assertAlmostEqual(flota.s_total[i], coche.s_total, places=9)
                self.assertAlmostEqual(flota.v[i], coche.v, places=9)
        self.assertGreater(coches[0].v, 2.0)
        self.assertLess(coches[1].v, 0.0)
        self.assertNotEqual(coches[1].rumbo, 0.0)
        self.assertLess(coches[2].v, 10.0)

    def test_penalizacion_choque_no_diverge(self):
        """La constante de aptitud de la flota es la de Coches."""
        self.assertEqual(_PENALIZACION_CHOQUE, Coches.PENALIZACION_CHOQUE)
        # Y Flota la lee de la plantilla, no de la constante del módulo.

        class _CochesPenalizacion(Coches):
            PENALIZACION_CHOQUE = 77.0

        plantilla = _CochesPenalizacion(pista=pista_por_defecto())
        flota = Flota(plantilla, _poblacion(np.random.default_rng(5), 2))
        flota.n_choques[0] = 2
        self.assertAlmostEqual(float(flota.aptitudes()[0]), -154.0)


class TestFlotaSphereTracingStats(unittest.TestCase):
    """Contadores del sphere tracing en Flota tras evaluar."""

    def test_stats_sphere_tracing_despues_de_evaluar(self):
        """pasos/fallbacks/rayos coherentes tras una evaluación corta."""
        from neuro_engine.flota import Flota

        plantilla = Coches(pista=pista_por_nombre("monaco"), legacy=True)
        rng = np.random.default_rng(5)
        poblacion = rng.normal(0.0, 0.5, size=(4, 68))
        flota = Flota(
            plantilla, poblacion, semillas_episodio=np.arange(4, dtype=np.int64)
        )
        flota.evaluar(max_pasos=50)
        stats = flota.stats_sphere_tracing()
        self.assertEqual(stats["rayos"], 7 * int(flota.pasos.sum()))
        self.assertGreater(stats["pasos"], 0)
        self.assertGreaterEqual(stats["fallbacks"], 0)
        self.assertLess(
            stats["fallbacks"], max(1, stats["rayos"] // 100)
        )
        self.assertGreater(stats["pasos_por_rayo"], 0.0)


class TestFlotaDeterminismo(unittest.TestCase):
    """Misma semilla -> mismo resultado con 1 hilo y con todos."""

    def test_determinismo_1_vs_n_hilos(self):
        """Aptitudes bit a bit idénticas con 1 y con 8 hilos."""
        rng = np.random.default_rng(7)
        poblacion = _poblacion(rng, 12)
        semillas = [42 + i for i in range(12)]
        plantilla = _plantilla_monaco_clima()
        try:
            set_num_threads(1)
            apt_1, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
            set_num_threads(8)
            apt_n, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
        finally:
            set_num_threads(8)
        np.testing.assert_allclose(apt_1, apt_n, rtol=0, atol=0)

    def test_determinismo_repetir_evaluacion(self):
        """Dos evaluaciones por lotes seguidas dan lo mismo."""
        rng = np.random.default_rng(19)
        poblacion = _poblacion(rng, 6)
        semillas = [42 + i for i in range(6)]
        plantilla = Coches(pista=pista_por_defecto(), semilla_viento=3)
        apt_a, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
        apt_b, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
        np.testing.assert_allclose(apt_a, apt_b, rtol=0, atol=0)


class TestFlotaClima(unittest.TestCase):
    """El factor clima afecta igual en ambos caminos."""

    def test_factor_clima_igual_en_ambos_caminos(self):
        """Con lluvia/nieve, μ_efectivo y aptitud coinciden lote/escalar."""
        rng = np.random.default_rng(23)
        poblacion = _poblacion(rng, 6)
        semillas = [42 + i for i in range(6)]
        plantilla = _plantilla_monaco_clima()
        apt_lote, tel_lote = evaluar_poblacion_lote(
            plantilla, poblacion, semillas
        )
        apt_esc, tel_esc = _episodios_escalares(
            _plantilla_monaco_clima, poblacion, semillas
        )
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)
        factor = factor_mu_clima(5.0, 2.0)
        self.assertLess(factor, 1.0)
        for tel in list(tel_lote) + list(tel_esc):
            self.assertAlmostEqual(tel["factor_mu_clima"], factor, places=12)
            self.assertAlmostEqual(
                tel["mu_efectivo"],
                1.0 * (0.5 + 0.5 * tel["desgaste"]) * factor,
                places=9,
            )

    def test_clima_cambia_la_aptitud(self):
        """El clima no es decorativo: con lluvia/nieve la aptitud cambia."""
        rng = np.random.default_rng(29)
        poblacion = _poblacion(rng, 6)
        semillas = [42 + i for i in range(6)]
        apt_seco, _ = evaluar_poblacion_lote(
            Coches(pista=pista_por_nombre("monaco")), poblacion, semillas
        )
        apt_lluvia, _ = evaluar_poblacion_lote(
            _plantilla_monaco_clima(), poblacion, semillas
        )
        self.assertFalse(np.allclose(apt_seco, apt_lluvia))


class TestCarreraLote(unittest.TestCase):
    """Carrera por lotes reproduce la carrera escalar."""

    def test_carrera_lote_equivale_escalar(self):
        """12 autos, 120 pasos en Mónaco con viento: mismo progreso."""
        rng = np.random.default_rng(31)
        poblacion = _poblacion(rng, 12)
        pista = pista_por_nombre("monaco")

        def _correr(usar_flota):
            carrera = Carrera(
                pista, poblacion, max_pasos=1500, semilla=42,
                semilla_viento=7, usar_flota=usar_flota,
                # Sin pits: la flota no modela la entrada al carril.
                pits_activo=False,
            )
            for _ in range(120):
                carrera.paso()
            return carrera

        esc = _correr(False)
        lote = _correr(True)
        for ce, cl in zip(esc.coches, lote.coches):
            self.assertAlmostEqual(cl.s_total, ce.s_total, places=9)
            self.assertAlmostEqual(cl.x, ce.x, places=9)
            self.assertAlmostEqual(cl.y, ce.y, places=9)
            self.assertAlmostEqual(cl.v, ce.v, places=9)
            self.assertEqual(cl.pasos, ce.pasos)
            self.assertEqual(cl.chocado, ce.chocado)
            self.assertEqual(cl.n_choques, ce.n_choques)
        self.assertEqual(lote.ranking(), esc.ranking())

    def test_carrera_lote_choque_entre_autos(self):
        """Dos autos solapados: el choque cuenta igual en ambos caminos.

        Cubre la sincronización ligera (``solo_choques``): la pérdida de
        velocidad del choque la aplica Python entre pasos y la flota la
        recoge en el paso siguiente.
        """
        rng = np.random.default_rng(37)
        poblacion = _poblacion(rng, 2)
        pista = pista_por_nombre("monaco")

        def _correr(usar_flota):
            carrera = Carrera(
                pista, poblacion, max_pasos=1500, semilla=42,
                semilla_viento=7, usar_flota=usar_flota,
                # Sin pits: la flota no modela la entrada al carril.
                pits_activo=False,
            )
            # Solapar los dos autos en la salida para forzar el choque.
            carrera.coches[1].colocar_en(0.0, 0.0)
            for _ in range(30):
                carrera.paso()
            return carrera

        esc = _correr(False)
        lote = _correr(True)
        for ce, cl in zip(esc.coches, lote.coches):
            self.assertEqual(cl.n_choques, ce.n_choques)
            self.assertAlmostEqual(cl.s_total, ce.s_total, places=9)
            self.assertAlmostEqual(cl.v, ce.v, places=9)
        self.assertGreater(esc.coches[0].n_choques, 0)


class TestFlotaDano(unittest.TestCase):
    """Daño por choques: la flota lo modela igual que el camino escalar."""

    def test_desde_coches_copia_dano_y_retiro(self):
        """Flota.desde_coches copia dano, combustible (con fuga) y retirado."""
        pista = pista_por_nombre("monaco")
        coche = Coches(pista=pista)
        coche.v = 20.0
        d_dano = coche.registrar_dano(20.0)
        self.assertGreater(d_dano, 0.0)
        flota = Flota.desde_coches([coche], np.zeros((1, 86)))
        self.assertAlmostEqual(flota.dano[0], coche.dano, places=12)
        self.assertAlmostEqual(
            flota.combustible[0], coche.combustible, places=12
        )
        self.assertEqual(bool(flota.retirado[0]), coche.retirado)
        self.assertAlmostEqual(
            flota.telemetrias()[0]["dano"], coche.dano, places=12
        )
        # Retiro: la copia también lleva retirado=True.
        coche.registrar_dano(100.0)
        self.assertTrue(coche.retirado)
        flota_ret = Flota.desde_coches([coche], np.zeros((1, 86)))
        self.assertTrue(bool(flota_ret.retirado[0]))
        self.assertTrue(flota_ret.telemetrias()[0]["retirado"])

    def test_sincronizar_solo_choques_copia_dano(self):
        """La sincronización ligera copia el daño del choque entre autos."""
        pista = pista_por_nombre("monaco")
        coche = Coches(pista=pista)
        flota = Flota.desde_coches([coche], np.zeros((1, 86)))
        self.assertEqual(flota.dano[0], 0.0)
        coche.v = 20.0
        coche.registrar_choque_entre_autos()
        flota.sincronizar_desde_coches([coche], solo_choques=True)
        self.assertAlmostEqual(flota.dano[0], coche.dano, places=12)
        self.assertAlmostEqual(
            flota.combustible[0], coche.combustible, places=12
        )
        self.assertEqual(flota.n_choques[0], coche.n_choques)

    def test_retirado_no_avanza_en_flota(self):
        """Un auto retirado (D = 1.0) no se mueve en el paso por lotes."""
        pista = pista_por_nombre("monaco")
        coche = Coches(pista=pista)
        coche.v = 20.0
        coche.registrar_dano(100.0)
        self.assertTrue(coche.retirado)
        flota = Flota.desde_coches([coche], np.zeros((1, 86)))
        x0 = float(flota.x[0])
        y0 = float(flota.y[0])
        pasos0 = int(flota.pasos[0])
        flota.paso()
        self.assertEqual(float(flota.x[0]), x0)
        self.assertEqual(float(flota.y[0]), y0)
        self.assertEqual(int(flota.pasos[0]), pasos0)

    def test_carrera_lote_choque_con_dano(self):
        """Dos autos solapados con daño activo: daño igual en ambos caminos.

        Igual que test_carrera_lote_choque_entre_autos pero con
        pits_activo=True (el daño activo): el daño del choque entre autos
        lo registra Python y la flota lo recoge en la sincronización
        ligera (``solo_choques``).
        """
        rng = np.random.default_rng(37)
        poblacion = _poblacion(rng, 2)
        pista = pista_por_nombre("monaco")

        def _correr(usar_flota):
            carrera = Carrera(
                pista, poblacion, max_pasos=1500, semilla=42,
                semilla_viento=7, usar_flota=usar_flota,
            )
            carrera.coches[1].colocar_en(0.0, 0.0)
            for _ in range(30):
                carrera.paso()
            return carrera

        esc = _correr(False)
        lote = _correr(True)
        for ce, cl in zip(esc.coches, lote.coches):
            self.assertEqual(cl.n_choques, ce.n_choques)
            self.assertAlmostEqual(cl.dano, ce.dano, places=9)
            self.assertAlmostEqual(cl.s_total, ce.s_total, places=9)
            self.assertAlmostEqual(cl.v, ce.v, places=9)
            self.assertAlmostEqual(cl.combustible, ce.combustible, places=9)
            self.assertEqual(cl.retirado, ce.retirado)
            self.assertEqual(cl.t_frenada, ce.t_frenada)
        self.assertGreater(esc.coches[0].n_choques, 0)
        self.assertGreater(esc.coches[0].dano, 0.0)


class TestEntrenarLote(unittest.TestCase):
    """entrenar(usar_flota=True) reproduce el entrenamiento escalar."""

    def test_entrenar_lote_equivale_escalar(self):
        """2 generaciones × 12 individuos, con viento: mismo historial."""
        cfg = ConfigEvolucion(tam_poblacion=12)
        kwargs = dict(
            generaciones=2, semilla=42, max_pasos=1500, verbose=False,
        )
        amb_esc = Coches(pista=pista_por_defecto(), semilla_viento=3)
        res_esc = entrenar(amb_esc, cfg, **kwargs)
        amb_lote = Coches(pista=pista_por_defecto(), semilla_viento=3)
        res_lote = entrenar(amb_lote, cfg, usar_flota=True, **kwargs)
        self.assertEqual(len(res_lote["historial"]), 2)
        for h_e, h_l in zip(res_esc["historial"], res_lote["historial"]):
            for clave in ("max", "media", "mediana", "min", "desviacion"):
                self.assertAlmostEqual(h_l[clave], h_e[clave], places=9)
        self.assertAlmostEqual(
            res_lote["mejor_aptitud"], res_esc["mejor_aptitud"], places=9
        )
        np.testing.assert_allclose(
            res_lote["mejor_genoma"], res_esc["mejor_genoma"],
            rtol=0, atol=0,
        )


if __name__ == "__main__":
    unittest.main()


#: Pista circular (R=30 m) para probar vueltas>0 sin depender de checkpoints.
def _pista_circular(radio=30.0, n=256):
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    puntos = np.column_stack([radio * np.cos(ang), radio * np.sin(ang)])
    return Pista(puntos, semiancho=5.0)


def _genoma_vueltas():
    """Giro con puerta por velocidad: recto al acelerar, giro de 30 m a v=11.

    Red 11->6->2 (layout W fila-major (n_in, n_out)): W1[7,0]=30 (idx 42)
    con b1[0]=-11.79 (idx 66) abre el giro al pasar v~8; W2[0,0]=b2[0]=0.1139
    (idx 72 y 84) da steer~0.224 a v=11 (radio de giro ~30 m); z1=0 da
    v_target=11 m/s. Una vuelta son 2*pi*30/11 = 17.1 s = 1028 pasos.
    """
    g = np.zeros(86)
    g[42] = 30.0
    g[66] = -11.79
    g[72] = 0.1139
    g[84] = 0.1139
    return g


def _genoma_freno():
    """Frena al acortarse el rayo central: crucero a ~14 m/s y frenada fuerte.

    W1[3,1]=40 (idx 19) con b1[1]=-38 (idx 67) conmuta la oculta 1 cuando el
    rayo central baja de ~34 m; W2[1,1]=3.8 (idx 75) y b2[1]=-3.2 (idx 85)
    dan z1~0.46 en abierto (v_target~14) y z1~-6.9 con muro cerca (frenada).
    """
    g = np.zeros(86)
    g[19] = 40.0
    g[67] = -38.0
    g[75] = 3.8
    g[85] = -3.2
    return g


class TestFlotaVueltasFrenada(unittest.TestCase):
    """Equivalencia lote/escalar con vueltas>0 y t_frenada no-None (m3)."""

    def test_vueltas_mayor_cero_equivale(self):
        """En pista circular el auto da >= 1 vuelta: igual en ambos caminos."""
        pista = _pista_circular()
        genoma = _genoma_vueltas()
        poblacion = np.array([genoma, genoma])
        semillas = [42, 43]
        plantilla = Coches(pista=pista, max_pasos=1500, pits_activo=False, n_salidas=2)
        apt_lote, tel_lote = evaluar_poblacion_lote(
            plantilla, poblacion, semillas, max_pasos=1500
        )
        apt_esc, tel_esc = _episodios_escalares(
            lambda: Coches(pista=pista, max_pasos=1500, pits_activo=False, n_salidas=2), poblacion, semillas
        )
        self.assertGreaterEqual(int(tel_lote[0]["vueltas"]), 1)
        self.assertGreaterEqual(int(tel_esc[0]["vueltas"]), 1)
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)
        for tel_e, tel_l in zip(tel_esc, tel_lote):
            _assert_telemetrias_casi_iguales(self, tel_e, tel_l)

    def test_t_frenada_no_none_equivale(self):
        """Frenada tras velocidad alta: t_frenada no-None e igual en ambos."""
        genoma = _genoma_freno()
        poblacion = np.array([genoma])
        semillas = [42]
        plantilla = Coches(pista=pista_por_defecto(), max_pasos=1500, pits_activo=False, n_salidas=2)
        apt_lote, tel_lote = evaluar_poblacion_lote(
            plantilla, poblacion, semillas, max_pasos=1500
        )
        apt_esc, tel_esc = _episodios_escalares(
            lambda: Coches(pista=pista_por_defecto(), max_pasos=1500, pits_activo=False, n_salidas=2),
            poblacion, semillas,
        )
        self.assertIsNotNone(tel_lote[0]["t_frenada"])
        self.assertIsNotNone(tel_esc[0]["t_frenada"])
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)
        for tel_e, tel_l in zip(tel_esc, tel_lote):
            _assert_telemetrias_casi_iguales(self, tel_e, tel_l)

    def test_evaluar_genomas_v2_80(self):
        """Genomas v2 (80) se expanden igual en ambos caminos."""
        rng = np.random.default_rng(43)
        poblacion = _poblacion(rng, 4, n_param=80)
        semillas = [7, 8, 9, 10]
        plantilla = Coches(pista=pista_por_defecto())
        apt_lote, _ = evaluar_poblacion_lote(plantilla, poblacion, semillas)
        apt_esc, _ = _episodios_escalares(
            lambda: Coches(pista=pista_por_defecto()), poblacion, semillas
        )
        np.testing.assert_allclose(apt_lote, apt_esc, rtol=0, atol=0)


class TestFlotaMaxPasos(unittest.TestCase):
    """Guarda de max_pasos en Flota.evaluar (m3)."""

    def test_evaluar_max_pasos_mayor_que_plantilla(self):
        """Flota.evaluar(max_pasos > plantilla.max_pasos) lanza ValueError."""
        plantilla = Coches(pista=pista_por_defecto())
        flota = Flota(plantilla, _poblacion(np.random.default_rng(5), 2))
        with self.assertRaises(ValueError):
            flota.evaluar(max_pasos=plantilla.max_pasos + 1)


class TestCarreraClimaLote(unittest.TestCase):
    """Carrera por lotes con clima y precedencia viento/clima (m3, M6, m4)."""

    def test_carrera_lote_clima_equivale_escalar(self):
        """12 autos, 120 pasos en Mónaco con clima: mismo progreso."""
        rng = np.random.default_rng(47)
        poblacion = _poblacion(rng, 12)
        pista = pista_por_nombre("monaco")

        def _correr(usar_flota):
            carrera = Carrera(
                pista, poblacion, max_pasos=1500, semilla=42,
                clima=dict(CLIMA_LLUVIA_NIEVE), usar_flota=usar_flota,
                # Sin pits: la flota no modela la entrada al carril.
                pits_activo=False,
            )
            for _ in range(120):
                carrera.paso()
            return carrera

        esc = _correr(False)
        lote = _correr(True)
        for ce, cl in zip(esc.coches, lote.coches):
            self.assertAlmostEqual(cl.s_total, ce.s_total, places=9)
            self.assertAlmostEqual(cl.x, ce.x, places=9)
            self.assertAlmostEqual(cl.y, ce.y, places=9)
            self.assertAlmostEqual(cl.v, ce.v, places=9)
            self.assertEqual(cl.pasos, ce.pasos)
            self.assertEqual(cl.chocado, ce.chocado)
            self.assertEqual(cl.n_choques, ce.n_choques)
        self.assertEqual(lote.ranking(), esc.ranking())

    def test_carrera_precedencia_viento_igual_que_coches(self):
        """M6: mismos args de clima/viento dan el mismo viento en ambos."""
        pista = pista_por_nombre("monaco")
        clima = dict(CLIMA_LLUVIA_NIEVE)
        amb = Coches(pista=pista, clima=clima, semilla_viento=99, semilla_clima=42)
        carrera = Carrera(
            pista, _poblacion(np.random.default_rng(3), 2),
            semilla_viento=99, clima=clima, semilla_clima=42,
        )
        np.testing.assert_allclose(
            carrera.viento.base, amb.viento.base, rtol=0, atol=0
        )
        self.assertEqual(carrera.viento.semilla, amb.viento.semilla)

    def test_carrera_legacy_anula_clima_y_viento(self):
        """M6: Carrera legacy=True no deja clima/viento poblados."""
        pista = pista_por_nombre("monaco")
        # En legacy los Coches usan la red v1 (68 params).
        carrera = Carrera(
            pista, _poblacion(np.random.default_rng(3), 2, n_param=68),
            clave_clima="monaco", semilla_viento=7, legacy=True,
        )
        self.assertIsNone(carrera.clima)
        self.assertIsNone(carrera.viento)
        for coche in carrera.coches:
            self.assertIsNone(coche.clima)
            self.assertIsNone(coche.viento)

    def test_parrilla_hacia_atras_sin_vuelta_falsa(self):
        """m4: 20 autos en parrilla detrás de la línea, sin vuelta regalada."""
        rng = np.random.default_rng(41)
        poblacion = _poblacion(rng, 20)
        pista = pista_por_nombre("monaco")
        carrera = Carrera(
            pista, poblacion, max_pasos=1500, semilla=42, semilla_viento=7,
        )
        self.assertEqual(carrera.coches[0]._s_ultimo, 0.0)
        self.assertAlmostEqual(
            carrera.coches[19]._s_ultimo, pista.longitud_total - 72.0, places=9
        )
        for _ in range(30):
            carrera.paso()
        for coche in carrera.coches:
            self.assertEqual(coche.vueltas, 0)


class TestEntrenarCLI(unittest.TestCase):
    """CLI entrenar.main con --evaluacion-lote y --resume (m3) y meta v3 (M3)."""

    def test_cli_evaluacion_lote_equivale_escalar(self):
        """CLI --evaluacion-lote da la misma aptitud que el escalar."""
        with tempfile.TemporaryDirectory() as tmp:
            base = ["--ambiente", "coches", "--poblacion", "12",
                    "--generaciones", "2", "--semilla", "42",
                    "--max-pasos", "200", "--sin-precalentar"]
            rc_lote = entrenar_main(
                base + ["--evaluacion-lote", "--salida", tmp + "/lote"]
            )
            rc_esc = entrenar_main(base + ["--salida", tmp + "/esc"])
            self.assertEqual(rc_lote, 0)
            self.assertEqual(rc_esc, 0)
            with open(tmp + "/lote/log.json") as f:
                log_lote = json.load(f)
            with open(tmp + "/esc/log.json") as f:
                log_esc = json.load(f)
            self.assertAlmostEqual(
                log_lote["mejor_aptitud"], log_esc["mejor_aptitud"], places=9
            )
            for h_l, h_e in zip(log_lote["historial"], log_esc["historial"]):
                self.assertAlmostEqual(h_l["max"], h_e["max"], places=9)

    def test_cli_resume_con_evaluacion_lote(self):
        """--resume + --evaluacion-lote reanuda y corre la gen restante."""
        with tempfile.TemporaryDirectory() as tmp:
            base = ["--ambiente", "coches", "--poblacion", "12",
                    "--generaciones", "2", "--semilla", "42",
                    "--max-pasos", "200", "--sin-precalentar",
                    "--checkpoint-cada", "1"]
            rc1 = entrenar_main(base + ["--salida", tmp + "/run1"])
            self.assertEqual(rc1, 0)
            rc2 = entrenar_main([
                "--resume", tmp + "/run1/checkpoint-gen-002",
                "--generaciones", "3", "--evaluacion-lote",
                "--sin-precalentar", "--salida", tmp + "/run2",
            ])
            self.assertEqual(rc2, 0)
            with open(tmp + "/run2/log.json") as f:
                log = json.load(f)
            self.assertEqual(len(log["historial"]), 1)
            self.assertEqual(log["meta"]["generaciones"], 3)

    def test_meta_observacion_version_v4(self):
        """Entrenar con tráfico registra la versión 4 de la observación."""
        cfg = ConfigEvolucion(tam_poblacion=8)
        amb = Coches(pista=pista_por_defecto())
        res = entrenar(
            amb, cfg, generaciones=1, semilla=42, max_pasos=50, verbose=False
        )
        self.assertEqual(res["meta"]["observacion_version"], 4)
