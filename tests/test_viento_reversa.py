"""Pruebas de viento (determinismo, arrastre) y reversa (giro, progreso, stall).

Cubre la observación v2 (10 entradas, red 10 -> 6 -> 2 = 80 parámetros),
el modo legacy v1 (8 entradas, 68) y la compatibilidad del checkpoint
gen-27 (población de 68 parámetros) con el ambiente v2.
"""

import math
import unittest
from pathlib import Path

import numpy as np

from neuro_engine.ambientes.coches import (
    Coches,
    expandir_genoma_legacy,
    expandir_poblacion_a_v3,
    expandir_poblacion_legacy,
)
from neuro_engine.evolucion import cargar_checkpoint
from neuro_engine.registro_pistas import pista_por_nombre
from neuro_engine.viento import CampoViento

REPO = Path(__file__).resolve().parent.parent


class TestCampoViento(unittest.TestCase):
    """Determinismo del campo y atenuación en el túnel."""

    def test_misma_semilla_mismo_campo(self) -> None:
        """Dos campos con la misma semilla dan el mismo viento en todo punto."""
        a = CampoViento(42)
        b = CampoViento(42)
        for x, y, t in [(0.0, 0.0, 0.0), (100.0, -50.0, 3.7), (-200.0, 80.0, 12.0)]:
            np.testing.assert_array_equal(a.viento_en(x, y, t), b.viento_en(x, y, t))
        self.assertEqual(a.parametros(), b.parametros())

    def test_semilla_distinta_campo_distinto(self) -> None:
        """Semillas distintas dan campos distintos en al menos un punto."""
        a = CampoViento(42)
        b = CampoViento(43)
        distintos = any(
            not np.allclose(a.viento_en(x, y, t), b.viento_en(x, y, t))
            for x, y, t in [(0.0, 0.0, 0.0), (50.0, 25.0, 1.0), (-80.0, 40.0, 5.0)]
        )
        self.assertTrue(distintos)

    def test_viento_varia_en_espacio_y_tiempo(self) -> None:
        """El campo no es uniforme: cambia con (x, y, t) por las ráfagas."""
        campo = CampoViento(7)
        w0 = campo.viento_en(0.0, 0.0, 0.0)
        w1 = campo.viento_en(60.0, 30.0, 0.0)
        w2 = campo.viento_en(0.0, 0.0, 10.0)
        self.assertFalse(np.allclose(w0, w1))
        self.assertFalse(np.allclose(w0, w2))

    def test_atenuacion_tunel(self) -> None:
        """Dentro del túnel el viento se multiplica por factor_tunel."""
        campo = CampoViento(42)
        campo.fijar_tunel(331.31, 418.31)
        self.assertAlmostEqual(campo.factor_en(331.31), 0.15)
        self.assertAlmostEqual(campo.factor_en(400.0), 0.15)
        self.assertAlmostEqual(campo.factor_en(418.30), 0.15)
        self.assertAlmostEqual(campo.factor_en(100.0), 1.0)
        self.assertAlmostEqual(campo.factor_en(418.31), 1.0)
        w_fuera = campo.viento_en_con_s(0.0, 0.0, 0.0, 100.0)
        w_dentro = campo.viento_en_con_s(0.0, 0.0, 0.0, 400.0)
        np.testing.assert_allclose(w_dentro, 0.15 * w_fuera, rtol=1e-9)


class TestArrastreViento(unittest.TestCase):
    """El arrastre usa |v_rel|^2: en contra frena más, a favor frena menos."""

    def _env_con_viento(self, wx: float) -> Coches:
        campo = CampoViento(1, base=(wx, 0.0), rafagas=[])
        env = Coches(viento=campo)
        env.reset(seed=1)
        return env

    def test_arrastre_contra_mayor_que_a_favor(self) -> None:
        """Un paso a v=20, v_target=20: dv(contra) < dv(sin) < dv(a favor)."""
        deltas = {}
        for nombre, wx in [("contra", -5.0), ("sin", 0.0), ("favor", 5.0)]:
            env = self._env_con_viento(wx) if wx != 0.0 else Coches()
            env.reset(seed=1)
            env.v = 20.0
            env.paso((0.0, 20.0))
            deltas[nombre] = env.v - 20.0
        self.assertLess(deltas["contra"], deltas["sin"])
        self.assertLess(deltas["sin"], deltas["favor"])

    def test_viento_en_contra_frena_la_aceleracion(self) -> None:
        """Acelerando a v_max 60 pasos, con viento en contra v es menor."""
        env_contra = self._env_con_viento(-5.0)
        env_libre = Coches()
        for env in (env_contra, env_libre):
            env.reset(seed=1)
            for _ in range(60):
                env.paso((0.0, env.v_max))
        self.assertLess(env_contra.v, env_libre.v)

    def test_empuje_lateral_desplaza_de_lado(self) -> None:
        """Viento lateral puro (+Y) desplaza el auto en +Y sin avanzar."""
        campo = CampoViento(1, base=(0.0, 5.0), rafagas=[])
        env = Coches(viento=campo)
        env.reset(seed=1)
        env.v = 0.0
        y_ini = env.y
        # v_target = v_rev para no acelerar: el desplazamiento es solo viento.
        for _ in range(60):
            env.paso((0.0, env.v_rev))
        self.assertGreater(env.y, y_ini + 0.5)

    def test_observacion_viento_en_marco_del_coche(self) -> None:
        """Sin viento obs[8:10] = 0.5; con viento de frente obs[8] > 0.5."""
        env = Coches()
        env.reset(seed=1)
        obs = env.observacion()
        self.assertEqual(obs.shape, (13,))
        self.assertAlmostEqual(obs[8], 0.5)
        self.assertAlmostEqual(obs[9], 0.5)

        campo = CampoViento(1, base=(5.0, 0.0), rafagas=[])
        env2 = Coches(viento=campo)
        env2.reset(seed=1)
        # Rumbo inicial de la pista por defecto: +X, viento (5,0) de frente
        # en el marco del coche -> W_long = +5 -> obs[8] = (0.5+1)/2 = 0.75.
        obs2 = env2.observacion()
        self.assertAlmostEqual(obs2[8], 0.75, places=6)
        self.assertAlmostEqual(obs2[9], 0.5, places=6)


class TestReversa(unittest.TestCase):
    """v_target negativa, giro invertido, progreso solo hacia adelante."""

    def test_v_target_llega_a_menos_tres(self) -> None:
        """z1 muy negativo -> v_target ~= -3 m/s (v2); legacy -> ~= v_min."""
        env = Coches()
        _, v_target = env.accion_desde_salida(np.array([0.0, -20.0]))
        self.assertAlmostEqual(v_target, -3.0, places=6)
        _, v_target_max = env.accion_desde_salida(np.array([0.0, 20.0]))
        self.assertAlmostEqual(v_target_max, 25.0, places=6)

        legacy = Coches(legacy=True)
        _, v_minimo = legacy.accion_desde_salida(np.array([0.0, -20.0]))
        self.assertAlmostEqual(v_minimo, legacy.v_min, places=6)

    def test_giro_invertido_en_reversa(self) -> None:
        """Con v < 0, steer +1 gira el rumbo al revés que hacia adelante."""
        env = Coches()
        env.reset(seed=1)
        env.v = -2.0
        rumbo_ini = env.rumbo
        for _ in range(30):
            env.paso((1.0, -2.0))
        self.assertLess(env.rumbo, rumbo_ini)

        env2 = Coches()
        env2.reset(seed=1)
        env2.v = 2.0
        rumbo_ini2 = env2.rumbo
        for _ in range(30):
            env2.paso((1.0, 2.0))
        self.assertGreater(env2.rumbo, rumbo_ini2)

    def test_reversa_no_suma_progreso(self) -> None:
        """120 pasos en reversa desde la salida: s_total sigue en 0."""
        env = Coches()
        env.reset(seed=1)
        env.v = 0.0  # reset() deja v = v_min (+2): sin esto los primeros
        # pasos hacia adelante sumarían ~0.15 m legítimos antes de que
        # v cruce a negativo; no es farmeo en reversa.
        for _ in range(120):
            env.paso((0.0, env.v_rev))
        self.assertAlmostEqual(env.s_total, 0.0, places=9)
        self.assertEqual(env.vueltas, 0)
        self.assertLess(env.v, 0.0)

    def test_stall_mide_avance_neto(self) -> None:
        """Retroceder no reinicia el stall: sin avance neto, estanca."""
        env = Coches(stall_pasos=10)
        env.reset(seed=1)
        for _ in range(50):
            if env.terminado():
                break
            env.paso((0.0, env.v_rev))
        self.assertTrue(env.estancado)

    def test_retroceder_y_reintentar_no_mata_si_recupera(self) -> None:
        """Avanza, retrocede 60 pasos y vuelve a avanzar: no estanca."""
        env = Coches()
        env.reset(seed=1)
        for _ in range(60):
            env.paso((0.0, 12.0))
        self.assertGreater(env.s_total, 1.0)
        for _ in range(60):
            env.paso((0.0, env.v_rev))
        for _ in range(120):
            if env.terminado():
                break
            env.paso((0.0, 12.0))
        self.assertFalse(env.estancado)
        self.assertGreater(env.s_total, 1.0)


class TestLegacyYCheckpoint(unittest.TestCase):
    """Modo legacy v1 y compatibilidad del checkpoint gen-27 (68)."""

    def test_modo_legacy(self) -> None:
        """legacy=True: 8 entradas, 68 parámetros, obs v1, sin reversa."""
        env = Coches(legacy=True)
        self.assertEqual(env.n_entradas, 8)
        self.assertEqual(env.red.n_parametros, 68)
        self.assertEqual(env.capas, [8, 6, 2])
        env.reset(seed=3)
        obs = env.observacion()
        self.assertEqual(obs.shape, (8,))
        self.assertTrue(np.all(obs >= 0.0) and np.all(obs <= 1.0))

    def test_expandir_genoma_legacy_es_identico_sin_viento(self) -> None:
        """El genoma expandido con W=0 da la misma salida que el original."""
        rng = np.random.default_rng(5)
        genoma68 = rng.normal(0.0, 0.7, size=68)
        genoma80 = expandir_genoma_legacy(genoma68)
        self.assertEqual(genoma80.shape, (80,))
        # Pesos nuevos (filas de viento) a cero.
        self.assertTrue(np.all(genoma80[48:60] == 0.0))

        env_v1 = Coches(legacy=True)
        env_v2 = Coches(combustible_en_obs=False, n_salidas=2)
        env_v1.reset(seed=9)
        env_v2.reset(seed=9)
        # La entrada 7 se normaliza distinto en v1 (v/v_max) y v2
        # ((v - v_rev)/(v_max - v_rev)): se iguala a mano para que la
        # única diferencia entre ambas observaciones sean las entradas
        # de viento (0.5, con pesos a cero en el genoma expandido).
        env_v2.v = (env_v1.v / env_v1.v_max) * (env_v2.v_max - env_v2.v_rev) + env_v2.v_rev
        obs_v1 = env_v1.observacion()
        obs_v2 = env_v2.observacion()
        np.testing.assert_allclose(obs_v2[:7], obs_v1[:7], rtol=1e-9, atol=1e-9)
        out_v1 = env_v1.red.forward(genoma68, obs_v1)
        out_v2 = env_v2.red.forward(genoma80, obs_v2)
        np.testing.assert_allclose(out_v1, out_v2, rtol=1e-9, atol=1e-9)

    def test_checkpoint_gen27_carga_y_corre_en_v3(self) -> None:
        """La población gen-27 (68) se expande y corre en el ambiente v3 (86)."""
        ruta = REPO / "runs" / "coches-200-g27-s42" / "checkpoint-gen-027"
        poblacion, generacion, _rng, _meta = cargar_checkpoint(str(ruta))
        self.assertEqual(generacion, 27)
        self.assertEqual(poblacion.shape, (200, 68))
        expandida = expandir_poblacion_a_v3(poblacion)
        self.assertEqual(expandida.shape, (200, 86))

        env = Coches(trafico_en_obs=False, n_salidas=2)
        self.assertEqual(env.red.n_parametros, 86)
        res = env.ejecutar_episodio(expandida[0], max_pasos=600, seed=42)
        self.assertTrue(math.isfinite(res["aptitud"]))
        self.assertGreaterEqual(res["aptitud"], 0.0)
        # Y también directo con el genoma de 68 (adaptación automática a v3).
        res2 = env.ejecutar_episodio(poblacion[0], max_pasos=600, seed=42)
        self.assertAlmostEqual(res["aptitud"], res2["aptitud"], places=9)

        env_legacy = Coches(legacy=True)
        res3 = env_legacy.ejecutar_episodio(poblacion[0], max_pasos=600, seed=42)
        self.assertTrue(math.isfinite(res3["aptitud"]))

    def test_episodio_v2_genoma_80_y_68_adaptado(self) -> None:
        """En v2 (combustible_en_obs=False, 80) corre un genoma de 80 y uno de 68 adaptado."""
        env_v2 = Coches(combustible_en_obs=False, n_salidas=2)
        self.assertEqual(env_v2.n_entradas, 10)
        self.assertEqual(env_v2.red.n_parametros, 80)

        rng = np.random.default_rng(13)
        genoma68 = rng.normal(0.0, 0.5, size=68)
        genoma80 = expandir_genoma_legacy(genoma68)
        self.assertEqual(genoma80.shape, (80,))

        res_directo = env_v2.ejecutar_episodio(genoma80, max_pasos=400, seed=42)
        res_adaptado = env_v2.ejecutar_episodio(genoma68, max_pasos=400, seed=42)
        self.assertTrue(math.isfinite(res_directo["aptitud"]))
        self.assertAlmostEqual(
            res_directo["aptitud"], res_adaptado["aptitud"], places=9
        )

    def test_episodio_v2_con_viento_determinista(self) -> None:
        """Dos episodios v2 con viento y misma semilla son idénticos."""
        env = Coches(semilla_viento=42)
        rng = np.random.default_rng(11)
        genoma = env.red.genoma_aleatorio(rng)
        res1 = env.ejecutar_episodio(genoma, max_pasos=300,
                                     registrar_trayectoria=True, seed=100)
        res2 = env.ejecutar_episodio(genoma, max_pasos=300,
                                     registrar_trayectoria=True, seed=100)
        self.assertEqual(res1["aptitud"], res2["aptitud"])
        self.assertEqual(res1["trayectoria"], res2["trayectoria"])


if __name__ == "__main__":
    unittest.main()


class TestFrenadoReversa(unittest.TestCase):
    """M2: frenar es reducir |v|; m1: sin reversa la velocidad no baja de 0."""

    def test_acelerar_en_reversa_usa_tau_acel(self):
        """v=-2 -> v_target=-3 usa tau_acel (dv ~ -0.025, no ~ -0.043)."""
        env = Coches(pista=pista_por_nombre("monaco"))
        env.reset(seed=1)
        env.v = -2.0
        env.paso((0.0, -3.0))
        self.assertGreater(env.v, -2.035)
        self.assertLess(env.v, -2.02)

    def test_frenar_desde_reversa_en_nieve_respeta_tope(self):
        """v=-2 -> v_target=+25 en nieve: dv <= mu_ef*g*DT (~0.041)."""
        env = Coches(
            pista=pista_por_nombre("monaco"), clima={"nieve_mm_h": 10.0}
        )
        env.reset(seed=1)
        mu_antes = env.mu_efectivo()
        env.v = -2.0
        env.paso((0.0, 25.0))
        tope = mu_antes * env.G * env.DT
        self.assertLessEqual(env.v - (-2.0), tope + 1e-9)
        self.assertGreater(env.v, -2.0)

    def test_reversa_false_no_baja_de_cero_con_viento_en_contra(self):
        """m1: con reversa=False un viento en contra no da v negativa."""
        campo = CampoViento(1, base=(-50.0, 0.0), rafagas=[])
        env = Coches(reversa=False, viento=campo)
        env.reset(seed=1)
        env.v = 0.0
        env.paso((0.0, 2.0))
        self.assertGreaterEqual(env.v, 0.0)


class TestTunelNoMutaCampo(unittest.TestCase):
    """m3: Coches en Mónaco no muta el CampoViento externo."""

    def test_coches_monaco_no_muta_campo_externo(self):
        campo = CampoViento(7)
        self.assertIsNone(campo.tunel_s)
        env = Coches(pista=pista_por_nombre("monaco"), viento=campo)
        self.assertIsNone(campo.tunel_s)
        self.assertIsNot(env.viento, campo)
        self.assertIsNotNone(env.viento.tunel_s)
        self.assertAlmostEqual(env.viento.factor_en(400.0), 0.15)
        # Reutilizar el campo en otra pista no hereda el túnel.
        env2 = Coches(pista=pista_por_nombre("spa"), viento=campo)
        self.assertIsNone(env2.viento.tunel_s)
