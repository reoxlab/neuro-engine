"""Pruebas unitarias y de humo para el ambiente Voladores (neuro_engine.ambientes.voladores)."""

import unittest
import numpy as np

from neuro_engine.ambientes.voladores import Voladores


class TestVoladoresDefaultsYTramoFinal(unittest.TestCase):
    """Verifica el límite de pasos por defecto (M1) y el tramo final de 2 columnas (M3)."""

    def test_max_pasos_default_permite_completar_circuito(self) -> None:
        """El default de max_pasos debe cubrir al menos los 16080 pasos hasta la columna 99."""
        env = Voladores()
        self.assertGreaterEqual(env.max_pasos, 16080)

    def test_tramo_final_dos_columnas_pegadas_al_techo(self) -> None:
        """Solo las columnas 98 y 99 quedan en y_techo=17.5; 95..97 siguen la regla normal."""
        for semilla in (0, 1, 7):
            with self.subTest(semilla=semilla):
                env = Voladores(tramo_final_techo=True)
                env.reset(seed=semilla)
                self.assertEqual(float(env.columnas[98]), 17.5)
                self.assertEqual(float(env.columnas[99]), 17.5)
                self.assertLess(float(env.columnas[95]), 17.5)
                self.assertLess(float(env.columnas[96]), 17.5)
                self.assertLess(float(env.columnas[97]), 17.5)

    def test_tramo_final_desactivado_no_llega_al_techo(self) -> None:
        """Con tramo_final_techo=False ninguna columna alcanza y_techo=17.5."""
        for semilla in (0, 1, 7):
            with self.subTest(semilla=semilla):
                env = Voladores(tramo_final_techo=False)
                env.reset(seed=semilla)
                self.assertTrue(np.all(env.columnas < 17.5))


class TestVoladoresCompletado(unittest.TestCase):
    """Verifica que las 100 columnas son completables con los defaults del ambiente."""

    def test_controlador_heuristico_completa_cien_columnas(self) -> None:
        """El controlador heurístico completa las 100 columnas con aptitud 110.0."""
        env = Voladores()
        env.reset(seed=42)

        while not env.terminado():
            obs = env.observacion()
            y_centro_siguiente = float(obs[3]) * env.ALTO_MUNDO + env.y
            accion = env.y < y_centro_siguiente - 0.3
            env.paso(accion)

        self.assertEqual(env.columnas_pasadas, 100)
        self.assertAlmostEqual(env.aptitud(), 110.0, places=9)
        self.assertTrue(env.terminado())


if __name__ == "__main__":
    unittest.main()
