"""Pruebas unitarias para la física del clima (neuro_engine.clima).

Invariantes: factor 1.0 en seco; monotonía decreciente; pisos M1 opción B
(0.58243729702558 lluvia, 0.29783727202505 nieve); banda ESTRICTA en todo
el intervalo típico (lluvia f ∈ [0.6, 0.7] en p ∈ [2, 5] mm/h, nieve
f ∈ [0.3, 0.4] en s ∈ [1, 3] mm/h; las constantes resuelven el sistema
2×2 de los bordes de banda, ver la nota de calibración en
neuro_engine.clima); combinación por mínimo, no por producto; ruido
determinista sin estado y acotado; visibilidad con piso de 2× semiancho;
conversión de la dirección meteorológica del viento; integración en Coches
(mu_efectivo, telemetría, observación v4 de 13 entradas, reproducibilidad)
y cableado en Carrera y en el CLI de entrenar.
"""

import math
import unittest

import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.carrera import Carrera
from neuro_engine.clima import (
    factor_mu_clima,
    factor_mu_lluvia,
    factor_mu_nieve,
    factor_visibilidad,
    r_max_efectivo,
    ruido_rayo,
    vector_viento_base,
)
from neuro_engine.clima_pistas import muestra_clima
from neuro_engine.entrenar import _crear_parser, main
from neuro_engine.pista import pista_monaco

#: Clima lluvioso de prueba (3 mm/h, sin nieve, viento 4 m/s del SE).
CLIMA_LLUVIA = {
    "clave": "monaco",
    "llueve": True,
    "precipitacion_mm_h": 3.0,
    "nieve_mm_h": 0.0,
    "viento_m_s": 4.0,
    "viento_direccion_grados": 135,
}

#: Clima con nieve de prueba (2 mm/h de nieve, sin lluvia).
CLIMA_NIEVE = {
    "clave": "invernal",
    "llueve": False,
    "precipitacion_mm_h": 0.0,
    "nieve_mm_h": 2.0,
    "viento_m_s": 2.0,
    "viento_direccion_grados": 0,
}

#: Clima seco de prueba (sin precipitación ni nieve, sin viento).
CLIMA_SECO = {
    "clave": "seco",
    "llueve": False,
    "precipitacion_mm_h": 0.0,
    "nieve_mm_h": 0.0,
}


def _genoma_aleatorio(env, semilla=7):
    rng = np.random.default_rng(semilla)
    return env.red.genoma_aleatorio(rng)


class TestFactorMu(unittest.TestCase):
    def test_seco_es_uno(self):
        self.assertEqual(float(factor_mu_lluvia(0.0)), 1.0)
        self.assertEqual(float(factor_mu_nieve(0.0)), 1.0)
        self.assertEqual(float(factor_mu_clima(0.0, 0.0)), 1.0)

    def test_monotonia_decreciente(self):
        for magnitud in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 25.0, 100.0):
            with self.subTest(magnitud=magnitud):
                self.assertLessEqual(
                    float(factor_mu_lluvia(magnitud + 1.0)),
                    float(factor_mu_lluvia(magnitud)),
                )
                self.assertLessEqual(
                    float(factor_mu_nieve(magnitud + 1.0)),
                    float(factor_mu_nieve(magnitud)),
                )
                self.assertLessEqual(
                    float(factor_mu_clima(magnitud + 1.0, 0.0)),
                    float(factor_mu_clima(magnitud, 0.0)),
                )

    def test_banda_lluvia_estricta(self):
        # M1 opción B (2026-12-01): bordes de banda exactos (f(2) = 0.7,
        # f(5) = 0.6) y malla densa dentro de [0.6, 0.7] en todo
        # p ∈ [2, 5] mm/h; al ser f monótona decreciente, los extremos
        # de la banda son los bordes del intervalo.
        self.assertAlmostEqual(float(factor_mu_lluvia(2.0)), 0.7, delta=1e-9)
        self.assertAlmostEqual(float(factor_mu_lluvia(5.0)), 0.6, delta=1e-9)
        for i in range(101):
            p = 2.0 + 3.0 * i / 100.0
            with self.subTest(p=p):
                self.assertGreaterEqual(float(factor_mu_lluvia(p)), 0.6 - 1e-9)
                self.assertLessEqual(float(factor_mu_lluvia(p)), 0.7 + 1e-9)

    def test_banda_nieve_estricta(self):
        # M1 opción B (2026-12-01): bordes de banda exactos (f(1) = 0.4,
        # f(3) = 0.3) y malla densa dentro de [0.3, 0.4] en todo
        # s ∈ [1, 3] mm/h; al ser f monótona decreciente, los extremos
        # de la banda son los bordes del intervalo.
        self.assertAlmostEqual(float(factor_mu_nieve(1.0)), 0.4, delta=1e-9)
        self.assertAlmostEqual(float(factor_mu_nieve(3.0)), 0.3, delta=1e-9)
        for i in range(101):
            s = 1.0 + 2.0 * i / 100.0
            with self.subTest(s=s):
                self.assertGreaterEqual(float(factor_mu_nieve(s)), 0.3 - 1e-9)
                self.assertLessEqual(float(factor_mu_nieve(s)), 0.4 + 1e-9)

    def test_pisos(self):
        # El factor nunca baja del piso y tiende a él con precipitación
        # extrema (tolerancia 0.01 a 100 mm/h). Pisos M1 opción B.
        self.assertGreaterEqual(float(factor_mu_lluvia(100.0)), 0.58243729702558)
        self.assertAlmostEqual(
            float(factor_mu_lluvia(100.0)), 0.58243729702558, delta=0.01
        )
        self.assertGreaterEqual(float(factor_mu_nieve(100.0)), 0.29783727202505)
        self.assertAlmostEqual(
            float(factor_mu_nieve(100.0)), 0.29783727202505, delta=0.01
        )
        self.assertGreaterEqual(float(factor_mu_clima(100.0, 100.0)), 0.29783727202505)
        for p in (0.0, 1.0, 5.0, 20.0):
            self.assertLessEqual(float(factor_mu_lluvia(p)), 1.0)
            self.assertLessEqual(float(factor_mu_nieve(p)), 1.0)

    def test_combinacion_es_minimo_no_producto(self):
        # Si nieva, la nieve manda: el combinado es el mínimo, no 0.645*0.313.
        self.assertAlmostEqual(
            float(factor_mu_clima(3.0, 2.0)),
            min(float(factor_mu_lluvia(3.0)), float(factor_mu_nieve(2.0))),
            places=12,
        )
        self.assertGreater(
            float(factor_mu_clima(3.0, 2.0)),
            float(factor_mu_lluvia(3.0)) * float(factor_mu_nieve(2.0)),
        )
        self.assertAlmostEqual(
            float(factor_mu_clima(3.0, 0.0)),
            float(factor_mu_lluvia(3.0)),
            places=12,
        )
        self.assertAlmostEqual(
            float(factor_mu_clima(0.0, 2.0)),
            float(factor_mu_nieve(2.0)),
            places=12,
        )

    def test_negativos_se_tratan_como_seco(self):
        self.assertEqual(float(factor_mu_lluvia(-2.0)), 1.0)
        self.assertEqual(float(factor_mu_nieve(-1.0)), 1.0)
        self.assertEqual(float(factor_mu_clima(-1.0, -1.0)), 1.0)


class TestRuidoRayo(unittest.TestCase):
    def test_determinista_misma_entrada(self):
        for args in ((7, 0, 0, 5.0), (7, 3, 2, 5.0), (42, 100, 6, 2.5)):
            self.assertEqual(float(ruido_rayo(*args)), float(ruido_rayo(*args)))

    def test_distinto_por_paso_rayo_y_semilla(self):
        base = float(ruido_rayo(7, 0, 0, 5.0))
        self.assertNotEqual(base, float(ruido_rayo(7, 1, 0, 5.0)))
        self.assertNotEqual(base, float(ruido_rayo(7, 0, 1, 5.0)))
        self.assertNotEqual(base, float(ruido_rayo(8, 0, 0, 5.0)))
        # Los 7 rayos de un mismo paso no son todos iguales.
        valores = {float(ruido_rayo(7, 0, i, 5.0)) for i in range(7)}
        self.assertGreater(len(valores), 1)

    def test_seco_es_cero_y_amplitud_acotada(self):
        self.assertEqual(float(ruido_rayo(7, 0, 3, 0.0)), 0.0)
        for p, tope in ((2.0, 0.6), (5.0, 1.5), (20.0, 3.0), (100.0, 3.0)):
            with self.subTest(p=p):
                for i in range(7):
                    self.assertLessEqual(
                        abs(float(ruido_rayo(7, 0, i, p))), tope + 1e-12
                    )

    def test_amplitud_crece_con_la_precipitacion(self):
        max_2 = max(abs(float(ruido_rayo(7, 0, i, 2.0))) for i in range(50))
        max_10 = max(abs(float(ruido_rayo(7, 0, i, 10.0))) for i in range(50))
        self.assertLessEqual(max_2, 0.6 + 1e-12)
        self.assertLessEqual(max_10, 3.0 + 1e-12)
        self.assertGreater(max_10, max_2)


class TestVisibilidad(unittest.TestCase):
    def test_seco_es_uno_y_decreciente(self):
        self.assertEqual(float(factor_visibilidad(0.0)), 1.0)
        self.assertGreater(
            float(factor_visibilidad(1.0)), float(factor_visibilidad(3.0))
        )
        self.assertGreater(
            float(factor_visibilidad(0.0)), float(factor_visibilidad(1.0))
        )

    def test_r_max_efectivo_con_piso_dos_semianchos(self):
        self.assertEqual(r_max_efectivo(42.0, 6.0, 0.0), 42.0)
        self.assertLess(r_max_efectivo(42.0, 6.0, 2.0), 42.0)
        # Con nieve extrema el alcance no baja de 2× semiancho (12 m).
        self.assertEqual(r_max_efectivo(42.0, 6.0, 100.0), 12.0)
        self.assertGreaterEqual(r_max_efectivo(42.0, 6.0, 20.0), 12.0)


class TestVectorViento(unittest.TestCase):
    def test_direccion_meteorologica_apunta_hacia_donde_sopla(self):
        # Viene del norte → sopla hacia el sur; del este → hacia el oeste.
        wx, wy = vector_viento_base(2.0, 0)
        self.assertAlmostEqual(wx, 0.0, places=12)
        self.assertAlmostEqual(wy, -2.0, places=12)
        wx, wy = vector_viento_base(2.0, 90)
        self.assertAlmostEqual(wx, -2.0, places=12)
        self.assertAlmostEqual(wy, 0.0, places=12)
        wx, wy = vector_viento_base(2.0, 180)
        self.assertAlmostEqual(wx, 0.0, places=12)
        self.assertAlmostEqual(wy, 2.0, places=12)
        wx, wy = vector_viento_base(2.0, 270)
        self.assertAlmostEqual(wx, 2.0, places=12)
        self.assertAlmostEqual(wy, 0.0, places=12)

    def test_monaco_viene_del_sureste_sopla_al_noroeste(self):
        wx, wy = vector_viento_base(3.0, 135)
        self.assertLess(wx, 0.0)
        self.assertGreater(wy, 0.0)
        self.assertAlmostEqual(math.hypot(wx, wy), 3.0, places=12)
        self.assertAlmostEqual(wx, -3.0 * math.sin(math.radians(135)), places=12)
        self.assertAlmostEqual(wy, -3.0 * math.cos(math.radians(135)), places=12)


class TestCochesConClima(unittest.TestCase):
    def test_mu_efectivo_con_clima(self):
        env_seco = Coches()
        env_lluvia = Coches(clima=dict(CLIMA_LLUVIA))
        env_nieve = Coches(clima=dict(CLIMA_NIEVE))
        # Desgaste inicial 1.0 y mu_compuesto 1.0: mu == factor de clima.
        self.assertAlmostEqual(env_seco.mu_efectivo(), 1.0, places=12)
        self.assertAlmostEqual(
            env_lluvia.mu_efectivo(),
            float(factor_mu_clima(3.0, 0.0)),
            places=12,
        )
        self.assertAlmostEqual(
            env_nieve.mu_efectivo(),
            float(factor_mu_clima(0.0, 2.0)),
            places=12,
        )
        self.assertLess(env_lluvia.mu_efectivo(), env_seco.mu_efectivo())
        self.assertLess(env_nieve.mu_efectivo(), env_lluvia.mu_efectivo())

    def test_mu_efectivo_por_clave_clima(self):
        env = Coches(pista=pista_monaco(), clave_clima="monaco", semilla_clima=7)
        self.assertIsNotNone(env.clima)
        self.assertEqual(env.clima["clave"], "monaco")
        self.assertLessEqual(env.mu_efectivo(), 1.0)
        tel = env.telemetria()
        self.assertAlmostEqual(
            tel["factor_mu_clima"],
            float(
                factor_mu_clima(
                    tel["precipitacion_mm_h"], tel["nieve_mm_h"]
                )
            ),
            places=12,
        )

    def test_viento_base_del_clima_apunta_segun_direccion(self):
        env = Coches(clima=dict(CLIMA_LLUVIA))
        self.assertIsNotNone(env.viento)
        base = env.viento.base
        self.assertAlmostEqual(float(base[0]), -4.0 * math.sin(math.radians(135)), places=12)
        self.assertAlmostEqual(float(base[1]), -4.0 * math.cos(math.radians(135)), places=12)

    def test_viento_explicito_manda_sobre_el_del_clima(self):
        from neuro_engine.viento import CampoViento

        campo = CampoViento(99, base=(1.0, 0.0), rafagas=[])
        env = Coches(clima=dict(CLIMA_LLUVIA), viento=campo)
        np.testing.assert_array_equal(env.viento.base, np.array([1.0, 0.0]))
        # La precipitación del clima se sigue aplicando aunque el viento no.
        self.assertLess(env.mu_efectivo(), 1.0)

    def test_telemetria_con_clima(self):
        env = Coches(clima=dict(CLIMA_LLUVIA))
        tel = env.telemetria()
        self.assertIn("factor_mu_clima", tel)
        self.assertIn("precipitacion_mm_h", tel)
        self.assertIn("nieve_mm_h", tel)
        self.assertAlmostEqual(tel["precipitacion_mm_h"], 3.0, places=12)
        self.assertAlmostEqual(tel["nieve_mm_h"], 0.0, places=12)
        self.assertAlmostEqual(
            tel["factor_mu_clima"], float(factor_mu_clima(3.0, 0.0)), places=12
        )
        self.assertAlmostEqual(tel["mu_efectivo"], tel["factor_mu_clima"], places=12)

    def test_observacion_sigue_con_13_entradas(self):
        """Comprueba que el clima conserva las 13 entradas de v4 en [0, 1]."""
        for clima in (None, CLIMA_LLUVIA, CLIMA_NIEVE):
            with self.subTest(clima=bool(clima)):
                env = Coches() if clima is None else Coches(clima=dict(clima))
                env.reset(seed=10)
                obs = env.observacion()
                self.assertEqual(obs.shape, (13,))
                self.assertTrue(np.all(obs >= 0.0))
                self.assertTrue(np.all(obs <= 1.0))

    def test_sin_clima_todo_igual_que_antes(self):
        # Clima seco sin viento: factor 1.0, sin ruido, mismo alcance →
        # observación y mu idénticos a no pasar clima.
        env_sin = Coches()
        env_seco = Coches(clima=dict(CLIMA_SECO))
        env_sin.reset(seed=10)
        env_seco.reset(seed=10)
        np.testing.assert_array_equal(env_sin.observacion(), env_seco.observacion())
        self.assertEqual(env_sin.mu_efectivo(), env_seco.mu_efectivo())
        self.assertEqual(env_sin.telemetria()["factor_mu_clima"], 1.0)

    def test_ruido_reproducible_entre_episodios_misma_semilla(self):
        env = Coches(clima=dict(CLIMA_LLUVIA))
        genoma = _genoma_aleatorio(env)
        res1 = env.ejecutar_episodio(
            genoma, max_pasos=300, registrar_trayectoria=True, seed=100
        )
        res2 = env.ejecutar_episodio(
            genoma, max_pasos=300, registrar_trayectoria=True, seed=100
        )
        self.assertEqual(res1["aptitud"], res2["aptitud"])
        self.assertEqual(res1["pasos"], res2["pasos"])
        self.assertEqual(res1["trayectoria"], res2["trayectoria"])

    def test_ruido_distinto_por_auto_con_misma_semilla_de_episodio(self):
        env_a = Coches(clima=dict(CLIMA_LLUVIA), semilla_ruido=0)
        env_b = Coches(clima=dict(CLIMA_LLUVIA), semilla_ruido=1)
        env_a.reset(seed=10)
        env_b.reset(seed=10)
        obs_a = env_a.observacion()
        obs_b = env_b.observacion()
        # Misma posición y rumbo: si el ruido fuera igual, los 7 rayos
        # coincidirían; con streams distintos al menos uno difiere.
        self.assertFalse(np.array_equal(obs_a[:7], obs_b[:7]))

    def test_lluvia_cambia_la_observacion_respecto_a_seco(self):
        env_seco = Coches(clima=dict(CLIMA_SECO))
        env_lluvia = Coches(clima=dict(CLIMA_LLUVIA))
        # Sin viento en el seco: las entradas 8-9 son neutras en ambos
        # (el viento del clima es débil); la diferencia debe venir de los
        # rayos con ruido.
        env_seco.reset(seed=10)
        env_lluvia.reset(seed=10)
        obs_seco = env_seco.observacion()
        obs_lluvia = env_lluvia.observacion()
        self.assertFalse(np.array_equal(obs_seco[:7], obs_lluvia[:7]))

    def test_nieve_reduce_el_alcance_de_los_rayos(self):
        # Rayo frontal en recta larga: en seco ve lejos; con nieve fuerte
        # el alcance efectivo se topa en 2× semiancho.
        env_seco = Coches()
        env_nieve = Coches(clima={"nieve_mm_h": 20.0, "precipitacion_mm_h": 0.0})
        env_seco.reset(seed=10)
        env_nieve.reset(seed=10)
        obs_seco = env_seco.observacion()
        obs_nieve = env_nieve.observacion()
        r_ef = r_max_efectivo(env_nieve.r_max, env_nieve.pista.semiancho, 20.0)
        self.assertAlmostEqual(r_ef, 2.0 * env_nieve.pista.semiancho, places=12)
        # El rayo frontal (índice 3) en seco supera el alcance con nieve.
        self.assertGreater(obs_seco[3] * env_seco.r_max, r_ef)


class TestCarreraConClima(unittest.TestCase):
    def test_clima_se_pasa_a_cada_auto_con_ruido_por_indice(self):
        pista = pista_monaco()
        genomas = [np.zeros(86), np.zeros(86)]
        carrera = Carrera(pista, genomas, max_pasos=100, clima=dict(CLIMA_LLUVIA))
        self.assertIsNotNone(carrera.clima)
        self.assertEqual(len(carrera.coches), 2)
        for i, coche in enumerate(carrera.coches):
            with self.subTest(i=i):
                self.assertEqual(coche.semilla_ruido, i)
                self.assertAlmostEqual(
                    coche.telemetria()["precipitacion_mm_h"], 3.0, places=12
                )
                self.assertLess(coche.mu_efectivo(), 1.0)
        self.assertNotEqual(
            carrera.coches[0]._semilla_ruido_episodio(),
            carrera.coches[1]._semilla_ruido_episodio(),
        )
        # El campo de viento viene del clima y es el mismo en ambos autos
        # (m3: cada Coches clona el campo, asi que ya no es el mismo objeto).
        self.assertIsNotNone(carrera.viento)
        self.assertIsNot(
            carrera.coches[0].viento, carrera.coches[1].viento
        )
        np.testing.assert_allclose(
            carrera.coches[0].viento.base, carrera.coches[1].viento.base
        )
        self.assertEqual(
            carrera.coches[0].viento.semilla, carrera.coches[1].viento.semilla
        )
        self.assertEqual(
            carrera.coches[0].viento.tunel_s, carrera.coches[1].viento.tunel_s
        )

    def test_clave_clima_muestrea_una_vez_para_toda_la_carrera(self):
        pista = pista_monaco()
        genomas = [np.zeros(86), np.zeros(86)]
        carrera = Carrera(
            pista, genomas, max_pasos=100, clave_clima="monaco", semilla_clima=7
        )
        esperado = muestra_clima("monaco", 7)
        self.assertEqual(carrera.clima, esperado)
        self.assertEqual(carrera.coches[0].clima, esperado)
        self.assertEqual(carrera.coches[1].clima, esperado)

    def test_carrera_sin_clima_igual_que_antes(self):
        pista = pista_monaco()
        genomas = [np.zeros(86)]
        carrera = Carrera(pista, genomas, max_pasos=100)
        self.assertIsNone(carrera.clima)
        self.assertEqual(carrera.coches[0].telemetria()["factor_mu_clima"], 1.0)


class TestCliClima(unittest.TestCase):
    def test_flags_clave_y_semilla_clima(self):
        args = _crear_parser().parse_args(
            ["--clave-clima", "monaco", "--semilla-clima", "7"]
        )
        self.assertEqual(args.clave_clima, "monaco")
        self.assertEqual(args.semilla_clima, 7)

    def test_entrenamiento_corto_con_clima(self):
        rc = main(
            [
                "--ambiente",
                "coches",
                "--pista",
                "monaco",
                "--clave-clima",
                "monaco",
                "--semilla-clima",
                "7",
                "--poblacion",
                "20",
                "--generaciones",
                "1",
                "--max-pasos",
                "50",
            ]
        )
        self.assertEqual(rc, 0)

    def test_flags_clima_rechazados_en_otro_ambiente(self):
        with self.assertRaises(SystemExit):
            main(["--ambiente", "cohetes", "--clave-clima", "monaco"])


if __name__ == "__main__":
    unittest.main()
