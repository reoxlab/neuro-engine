"""Pruebas unitarias para el módulo de red neuronal (neuro_engine.red)."""

import math
import unittest
import numpy as np

from neuro_engine.red import Red, contar_parametros


class TestContarParametros(unittest.TestCase):
    """Verifica el conteo de parámetros y validación de arquitecturas."""

    def test_arquitecturas_esperadas(self) -> None:
        """Comprueba el conteo exacto en las arquitecturas de los cinco ambientes."""
        casos = [
            ([8, 6, 2], 68),
            ([7, 8, 2], 82),
            ([6, 6, 1], 49),
            ([10, 8, 4], 124),
            ([7, 6, 3], 69),
        ]
        for capas, esperado in casos:
            with self.subTest(capas=capas):
                self.assertEqual(contar_parametros(capas), esperado)

    def test_menos_de_dos_capas_lanza_error(self) -> None:
        """Comprueba que menos de 2 capas provoca ValueError."""
        with self.assertRaises(ValueError):
            contar_parametros([])
        with self.assertRaises(ValueError):
            contar_parametros([4])


class TestForwardManual(unittest.TestCase):
    """Verifica la propagación hacia adelante, validaciones y reproducibilidad."""

    def test_forward_calculo_manual(self) -> None:
        """Compara forward de una red 2->2->1 contra el cálculo manual exacto."""
        red = Red([2, 2, 1], activaciones=["tanh", "lineal"])
        genoma = np.array(
            [0.5, -0.5, 0.25, 0.75, 0.1, -0.1, 1.0, 2.0, 0.5],
            dtype=np.float64,
        )
        x = np.array([1.0, 0.5], dtype=np.float64)

        salida = red.forward(genoma, x)
        esperado = math.tanh(0.725) * 1.0 + math.tanh(-0.225) * 2.0 + 0.5

        self.assertEqual(salida.shape, (1,))
        self.assertAlmostEqual(float(salida[0]), esperado, places=9)

    def test_forward_genoma_longitud_incorrecta(self) -> None:
        """Comprueba que un genoma de longitud distinta lanza ValueError."""
        red = Red([2, 2, 1], activaciones=["tanh", "lineal"])
        x = np.array([1.0, 0.5], dtype=np.float64)
        genoma_corto = np.zeros(red.n_parametros - 1, dtype=np.float64)
        genoma_largo = np.zeros(red.n_parametros + 1, dtype=np.float64)

        with self.assertRaises(ValueError):
            red.forward(genoma_corto, x)
        with self.assertRaises(ValueError):
            red.forward(genoma_largo, x)

    def test_genoma_aleatorio_reproducible(self) -> None:
        """Comprueba que dos generadores con igual semilla dan el mismo genoma."""
        red = Red([8, 6, 2], activaciones=["tanh", "lineal"])
        rng1 = np.random.default_rng(12345)
        rng2 = np.random.default_rng(12345)

        g1 = red.genoma_aleatorio(rng1)
        g2 = red.genoma_aleatorio(rng2)

        self.assertEqual(g1.shape, (red.n_parametros,))
        self.assertTrue(np.array_equal(g1, g2))

    def test_genoma_aleatorio_unificado_con_inicializar_poblacion(self) -> None:
        """Red.genoma_aleatorio muestrea todos los genes en N(0, 0.7) como inicializar_poblacion."""
        from neuro_engine.evolucion import inicializar_poblacion

        red = Red([8, 6, 2], activaciones=["tanh", "lineal"])
        rng1 = np.random.default_rng(9876)
        rng2 = np.random.default_rng(9876)

        g_red = red.genoma_aleatorio(rng1)
        pob = inicializar_poblacion(rng2, 1, red.n_parametros, escala=0.7)

        self.assertTrue(np.array_equal(g_red, pob[0]))


class TestActivaciones(unittest.TestCase):
    """Verifica Red.activaciones: misma semántica que forward, por capas."""

    def test_ultima_capa_coincide_con_forward(self) -> None:
        """La última capa de activaciones es idéntica a forward."""
        red = Red([2, 2, 1], activaciones=["tanh", "lineal"])
        genoma = np.array(
            [0.5, -0.5, 0.25, 0.75, 0.1, -0.1, 1.0, 2.0, 0.5],
            dtype=np.float64,
        )
        x = np.array([1.0, 0.5], dtype=np.float64)

        acts = red.activaciones(genoma, x)

        self.assertEqual([a.shape for a in acts], [(2,), (2,), (1,)])
        np.testing.assert_array_equal(acts[0], x)
        np.testing.assert_allclose(acts[-1], red.forward(genoma, x), rtol=0, atol=1e-12)
        # Oculta tanh: valores en (-1, 1) e iguales al cálculo manual.
        self.assertTrue(np.all(np.abs(acts[1]) < 1.0))
        self.assertAlmostEqual(float(acts[1][0]), math.tanh(0.725), places=12)
        self.assertAlmostEqual(float(acts[1][1]), math.tanh(-0.225), places=12)

    def test_arquitectura_coches_y_sigmoid(self) -> None:
        """Formas 8-6-2 y oculta sigmoid en (0, 1)."""
        rng = np.random.default_rng(7)
        red = Red([8, 6, 2], activaciones=["tanh", "lineal"])
        genoma = red.genoma_aleatorio(rng)
        x = rng.random(8)
        acts = red.activaciones(genoma, x)
        self.assertEqual([a.shape for a in acts], [(8,), (6,), (2,)])
        np.testing.assert_allclose(acts[-1], red.forward(genoma, x), rtol=0, atol=1e-12)

        red_sig = Red([2, 2, 1], activaciones=["sigmoid", "lineal"])
        g2 = np.array(
            [0.5, -0.5, 0.25, 0.75, 0.1, -0.1, 1.0, 2.0, 0.5],
            dtype=np.float64,
        )
        acts2 = red_sig.activaciones(g2, np.array([1.0, 0.5]))
        self.assertTrue(np.all((acts2[1] > 0.0) & (acts2[1] < 1.0)))

    def test_activaciones_valida_formas(self) -> None:
        """Genoma o entrada con forma incorrecta lanza ValueError."""
        red = Red([2, 2, 1], activaciones=["tanh", "lineal"])
        with self.assertRaises(ValueError):
            red.activaciones(np.zeros(red.n_parametros - 1), np.zeros(2))
        with self.assertRaises(ValueError):
            red.activaciones(np.zeros(red.n_parametros), np.zeros(3))


if __name__ == "__main__":
    unittest.main()
