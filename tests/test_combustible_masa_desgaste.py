"""Pruebas de combustible, masa variable, desgaste de llantas y compatibilidad v3.

Cubre la observación v3 (11 entradas, red 11 -> 6 -> 2 = 86 parámetros),
la física de consumo de combustible, inercia escalada por masa, desgaste de
llantas, caída de adherencia efectiva y compatibilidad de genomas v1/v2 en v3.
"""

import math
import unittest
from pathlib import Path

import numpy as np

from neuro_engine.ambientes.coches import (
    N_PARAMETROS_V1,
    N_PARAMETROS_V2,
    N_PARAMETROS_V3,
    Coches,
    expandir_genoma_a_v3,
    expandir_genoma_legacy,
    expandir_poblacion_a_v3,
)
from neuro_engine.entrenar import entrenar
from neuro_engine.evolucion import ConfigEvolucion, cargar_checkpoint

REPO = Path(__file__).resolve().parent.parent


class TestCombustible(unittest.TestCase):
    """Consumo de combustible, observación v3 y comportamiento con depósito vacío."""

    def test_combustible_empieza_lleno_y_entra_en_obs(self) -> None:
        """Comprueba el depósito lleno y las observaciones legacy v2 y v3. Devuelve None."""
        env = Coches(trafico_en_obs=False, n_salidas=2)
        env.reset(seed=1)
        self.assertEqual(env.n_entradas, 11)
        self.assertEqual(env.red.n_parametros, N_PARAMETROS_V3)
        self.assertAlmostEqual(env.combustible, env.F_max)
        obs = env.observacion()
        self.assertEqual(obs.shape, (11,))
        self.assertAlmostEqual(obs[10], 1.0)

        env.combustible = 0.5 * env.F_max
        self.assertAlmostEqual(env.observacion()[10], 0.5)

        env_v2 = Coches(combustible_en_obs=False, n_salidas=2)
        self.assertEqual(env_v2.n_entradas, 10)
        self.assertEqual(env_v2.red.n_parametros, N_PARAMETROS_V2)
        self.assertEqual(env_v2.observacion().shape, (10,))

    def test_modo_9_entradas_rechazado(self) -> None:
        """viento_en_obs=False + combustible_en_obs=True lanza ValueError; legacy=True no."""
        with self.assertRaises(ValueError):
            Coches(viento_en_obs=False, combustible_en_obs=True)
        env_legacy = Coches(legacy=True)
        self.assertEqual(env_legacy.n_entradas, 8)

    def test_combustible_baja_con_acelerador(self) -> None:
        """Más u implica más consumo por segundo; en vacío casi no baja."""
        env_full = Coches()
        env_full.reset(seed=1)
        env_full.v = 10.0
        for _ in range(60):
            env_full.paso((0.0, env_full.v_max))
        gasto_acel = env_full.F_max - env_full.combustible

        env_idle = Coches()
        env_idle.reset(seed=1)
        env_idle.v = 0.0
        for _ in range(60):
            env_idle.paso((0.0, 0.0))
        gasto_idle = env_idle.F_max - env_idle.combustible

        self.assertGreater(gasto_acel, gasto_idle)
        # En ralentí (v_target = 0, v = 0, u = 0) solo consume c0 * (m/m_ref) * 1s (~0.055 kg).
        self.assertLess(gasto_idle, 0.1)

    def test_sin_combustible_no_acelera_y_aplica_rodadura(self) -> None:
        """Con F = 0 y v_target = v_max, v no sube y la rodadura extra frena."""
        # Sin auto-pits: el test aisla la física de F = 0 (en s=0,
        # el box, con F < 30 el paso() entraría solo a pits).
        env = Coches(pits_activo=False)
        env.reset(seed=1)
        env.combustible = 0.0
        env.v = 15.0
        v_ini = env.v
        for _ in range(30):
            env.paso((0.0, env.v_max))
        self.assertLess(env.v, v_ini)
        self.assertEqual(env.combustible, 0.0)

        # Desde parado (v = 0) tampoco puede acelerar ni ir en reversa sin combustible.
        env.v = 0.0
        env.paso((0.0, env.v_max))
        self.assertAlmostEqual(env.v, 0.0, places=9)
        env.paso((0.0, env.v_rev))
        self.assertAlmostEqual(env.v, 0.0, places=9)

        # Con F = 0, v_target = 0 y v_target < v (p. ej. v_rev) marchan por inercia:
        # el cambio de v es solo arrastre + rodadura (sin frenada por tau).
        v_prueba = 15.0
        dv_arrastre_rod = -(
            env.k_arrastre * v_prueba * v_prueba + env.k_rodadura * env.G
        ) * env.DT

        env_cero = Coches(pits_activo=False)
        env_cero.reset(seed=1)
        env_cero.combustible = 0.0
        env_cero.v = v_prueba
        env_cero.paso((0.0, 0.0))
        dv_cero = env_cero.v - v_prueba

        env_menor = Coches(pits_activo=False)
        env_menor.reset(seed=1)
        env_menor.combustible = 0.0
        env_menor.v = v_prueba
        env_menor.paso((0.0, env_menor.v_rev))
        dv_menor = env_menor.v - v_prueba

        self.assertAlmostEqual(dv_cero, dv_arrastre_rod, delta=1e-6)
        self.assertAlmostEqual(dv_menor, dv_arrastre_rod, delta=1e-6)
        self.assertAlmostEqual(dv_cero, dv_menor, places=9)

    def test_telemetria_incluye_combustible_masa_desgaste_mu(self) -> None:
        """telemetria() expone combustible, masa, desgaste y mu_efectivo."""
        env = Coches()
        env.reset(seed=1)
        env.paso((0.0, env.v_max))
        tel = env.telemetria()
        for clave in ("combustible", "masa", "desgaste", "mu_efectivo"):
            self.assertIn(clave, tel)
            self.assertIsInstance(tel[clave], float)
        self.assertAlmostEqual(tel["masa"], env.m_base + env.combustible)
        self.assertAlmostEqual(tel["mu_efectivo"], env.mu_efectivo())


class TestMasa(unittest.TestCase):
    """Efecto de la masa m = m_base + F sobre tau efectivo en aceleración y frenada."""

    def test_masa_baja_al_gastar_y_tau_mejora(self) -> None:
        """Con mismo v y v_target, |delta_v| es mayor con F bajo que con F lleno."""
        # Aceleración: v = 10 -> v_target = v_max.
        env_lleno = Coches()
        env_lleno.reset(seed=1)
        env_lleno.v = 10.0
        env_lleno.paso((0.0, env_lleno.v_max))
        dv_lleno_acel = env_lleno.v - 10.0

        # Sin auto-pits: con F = 5.0 en s=0 (el box) el paso()
        # entraría solo a pits y v caería a 0.
        env_ligero = Coches(pits_activo=False)
        env_ligero.reset(seed=1)
        env_ligero.combustible = 5.0
        env_ligero.v = 10.0
        env_ligero.paso((0.0, env_ligero.v_max))
        dv_ligero_acel = env_ligero.v - 10.0

        self.assertGreater(dv_ligero_acel, dv_lleno_acel)

        # Frenada suave: v = 20 -> v_target = 18 (sin saturar el límite mu*g*DT).
        env_lleno.reset(seed=1)
        env_lleno.v = 20.0
        env_lleno.paso((0.0, 18.0))
        dv_lleno_freno = 20.0 - env_lleno.v

        env_ligero.reset(seed=1)
        env_ligero.combustible = 5.0
        env_ligero.v = 20.0
        env_ligero.paso((0.0, 18.0))
        dv_ligero_freno = 20.0 - env_ligero.v

        self.assertGreater(dv_ligero_freno, dv_lleno_freno)


class TestDesgasteYAgarre(unittest.TestCase):
    """Desgaste de llantas W y reducción de mu_efectivo."""

    def test_desgaste_baja_con_carga_lateral_y_longitudinal(self) -> None:
        """Girar a alta velocidad o frenar fuerte desgasta más que ir recto."""
        env_recta = Coches()
        env_recta.reset(seed=1)
        env_recta.v = 20.0
        for _ in range(30):
            env_recta.paso((0.0, 20.0))

        env_curva = Coches()
        env_curva.reset(seed=1)
        env_curva.v = 20.0
        for _ in range(30):
            env_curva.paso((1.0, 20.0))

        env_freno = Coches()
        env_freno.reset(seed=1)
        env_freno.v = 20.0
        for _ in range(30):
            env_freno.paso((0.0, env_freno.v_rev))

        self.assertLess(env_curva.desgaste, env_recta.desgaste)
        self.assertLess(env_freno.desgaste, env_recta.desgaste)

        # W nunca baja de 0 incluso con k_desgaste extremo.
        env_extremo = Coches(k_desgaste=100.0)
        env_extremo.reset(seed=1)
        env_extremo.v = 20.0
        for _ in range(60):
            env_extremo.paso((1.0, env_extremo.v_rev))
        self.assertEqual(env_extremo.desgaste, 0.0)

    def test_mu_cae_con_desgaste_y_limita_frenada(self) -> None:
        """Con W baja, mu_efectivo cae y el límite de frenada muerde más."""
        env_nuevo = Coches()
        env_nuevo.reset(seed=1)
        env_nuevo.v = 24.0

        # Sin auto-pits: con W = 0 en s=0 (el box) el paso()
        # entraría solo a pits en vez de frenar.
        env_gastado = Coches(pits_activo=False)
        env_gastado.reset(seed=1)
        env_gastado.desgaste = 0.0
        env_gastado.v = 24.0

        self.assertLess(env_gastado.mu_efectivo(), env_nuevo.mu_efectivo())
        self.assertAlmostEqual(env_gastado.mu_efectivo(), 0.5 * env_gastado.mu_compuesto)

        # Frenada máxima (v_target = v_rev): el límite mu_ef * g * DT recorta más con W=0
        # y la caída total tras arrastre no supera el tope del inicio del paso.
        tope_nuevo = env_nuevo.mu_efectivo() * env_nuevo.G * env_nuevo.DT
        tope_gastado = env_gastado.mu_efectivo() * env_gastado.G * env_gastado.DT
        env_nuevo.paso((0.0, env_nuevo.v_rev))
        env_gastado.paso((0.0, env_gastado.v_rev))
        dv_nuevo = 24.0 - env_nuevo.v
        dv_gastado = 24.0 - env_gastado.v
        self.assertGreater(dv_nuevo, dv_gastado)
        self.assertLessEqual(dv_nuevo, tope_nuevo + 1e-12)
        self.assertLessEqual(dv_gastado, tope_gastado + 1e-12)


class TestCompatibilidadV3(unittest.TestCase):
    """Expansión a v3 (86) y ejecución de checkpoints legacy (68 y 80)."""

    def test_expandir_genoma_a_v3_desde_v1_y_v2(self) -> None:
        """68 -> 86 y 80 -> 86 ponen ceros en las filas nuevas y conservan el resto."""
        rng = np.random.default_rng(17)
        g68 = rng.normal(0.0, 0.7, size=N_PARAMETROS_V1)
        g80 = expandir_genoma_legacy(g68)
        g86_desde_68 = expandir_genoma_a_v3(g68)
        g86_desde_80 = expandir_genoma_a_v3(g80)

        self.assertEqual(g86_desde_68.shape, (N_PARAMETROS_V3,))
        # En 68 -> 86, filas 8, 9 (viento) y 10 (combustible) = índices 48..66 en cero.
        self.assertTrue(np.all(g86_desde_68[48:66] == 0.0))
        np.testing.assert_allclose(g86_desde_68, g86_desde_80)

        pob68 = rng.normal(0.0, 0.7, size=(4, N_PARAMETROS_V1))
        pob86 = expandir_poblacion_a_v3(pob68)
        self.assertEqual(pob86.shape, (4, N_PARAMETROS_V3))

    def test_checkpoint_gen27_carga_y_corre_en_v3(self) -> None:
        """El checkpoint gen-27 (68) y un genoma v2 (80) corren en v3 (86)."""
        ruta = REPO / "runs" / "coches-200-g27-s42" / "checkpoint-gen-027"
        poblacion, generacion, _rng, _meta = cargar_checkpoint(str(ruta))
        self.assertEqual(generacion, 27)
        self.assertEqual(poblacion.shape, (200, N_PARAMETROS_V1))

        env_v3 = Coches(trafico_en_obs=False, n_salidas=2)
        self.assertEqual(env_v3.red.n_parametros, N_PARAMETROS_V3)

        g68 = poblacion[0]
        g86 = expandir_genoma_a_v3(g68)
        res_directo = env_v3.ejecutar_episodio(g68, max_pasos=600, seed=42)
        res_expandido = env_v3.ejecutar_episodio(g86, max_pasos=600, seed=42)
        self.assertTrue(math.isfinite(res_directo["aptitud"]))
        self.assertAlmostEqual(
            res_directo["aptitud"], res_expandido["aptitud"], places=9
        )

        # Genoma v2 (80) también corre directo o expandido a 86 con igual aptitud.
        rng = np.random.default_rng(99)
        g80 = rng.normal(0.0, 0.5, size=N_PARAMETROS_V2)
        res_v2_dir = env_v3.ejecutar_episodio(g80, max_pasos=400, seed=7)
        res_v2_exp = env_v3.ejecutar_episodio(
            expandir_genoma_a_v3(g80), max_pasos=400, seed=7
        )
        self.assertAlmostEqual(
            res_v2_dir["aptitud"], res_v2_exp["aptitud"], places=9
        )

        with self.assertRaises(ValueError):
            env_v3.adaptar_genoma(np.zeros(75, dtype=np.float64))

    def test_reanudar_entrenamiento_v1_y_v2_en_v3(self) -> None:
        """entrenar() reanuda poblaciones de 68 y 80 parámetros sobre Coches v3 (86)."""
        rng = np.random.default_rng(5)
        cfg = ConfigEvolucion(tam_poblacion=6, n_elites=1, n_exploradores=1)
        env = Coches(max_pasos=100, trafico_en_obs=False, n_salidas=2)
        for n_cols in (N_PARAMETROS_V1, N_PARAMETROS_V2):
            pob_ini = rng.normal(0.0, 0.5, size=(cfg.tam_poblacion, n_cols))
            res = entrenar(
                env,
                cfg,
                generaciones=2,
                semilla=11,
                max_pasos=100,
                poblacion_inicial=pob_ini,
                verbose=False,
            )
            self.assertEqual(len(res["mejor_genoma"]), N_PARAMETROS_V3)


if __name__ == "__main__":
    unittest.main()
