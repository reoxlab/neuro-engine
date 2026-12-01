"""Pruebas del precalentamiento Numba (neuro_engine.precalentar)."""

import unittest
import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.pista import pista_monaco
from neuro_engine.precalentar import KERNELS, precalentar
from neuro_engine.red import Red

#: Núcleos @njit que debe cubrir el registro (23 a 2026-11-30, con los
#: 3 de sphere tracing; si el trabajador de paralelización añade
#: kernels, esta lista crece con él).
NUCLEOS_ESPERADOS = {
    "rayo_segmento",
    "rayos_distancia",
    "sdf_pista_jit",
    "rayo_sphere_tracing_jit",
    "rayos_sphere_tracing",
    "forward_jit",
    "proyectar_jit",
    "punto_en_jit",
    "obb_vs_segmento_jit",
    "obb_vs_obb_jit",
    "obb_choca_muros_jit",
    "rayo_circulo",
    "_rayos_contra_circulos",
    "factor_mu_lluvia",
    "factor_mu_nieve",
    "factor_mu_clima",
    "factor_visibilidad",
    "_splitmix64",
    "ruido_rayo",
    "rayos_lote_jit",
    "viento_lote_jit",
    "paso_flota_jit",
    "evaluar_flota_jit",
}


class TestPrecalentarRegistro(unittest.TestCase):
    """El registro cubre todos los núcleos njit del paquete."""

    def test_registro_cubre_todos_los_nucleo(self) -> None:
        """Cada función @njit de src/neuro_engine tiene entrada de warmup."""
        registrados = {nombre for nombre, _ in KERNELS}
        self.assertEqual(registrados, NUCLEOS_ESPERADOS)

    def test_registro_sin_duplicados(self) -> None:
        """Ningún núcleo aparece dos veces en el registro."""
        nombres = [nombre for nombre, _ in KERNELS]
        self.assertEqual(len(nombres), len(set(nombres)))


class TestPrecalentarEjecucion(unittest.TestCase):
    """precalentar() ejecuta y devuelve tiempos por núcleo."""

    def test_precalentar_devuelve_tiempos(self) -> None:
        """Un tiempo >= 0 por núcleo registrado, en el orden del registro."""
        tiempos = precalentar()
        self.assertEqual(list(tiempos.keys()), [n for n, _ in KERNELS])
        for nombre, segundos in tiempos.items():
            self.assertGreaterEqual(segundos, 0.0, nombre)

    def test_precalentar_solo_filtra(self) -> None:
        """El parámetro `solo` calienta únicamente los núcleos pedidos."""
        tiempos = precalentar(solo=["forward_jit", "rayo_segmento"])
        self.assertEqual(set(tiempos.keys()), {"forward_jit", "rayo_segmento"})

    def test_segunda_llamada_muy_rapida(self) -> None:
        """Con los núcleos ya compilados, calentar es casi gratis."""
        precalentar()
        tiempos = precalentar()
        self.assertLess(sum(tiempos.values()), 1.0)


class TestPrecalentarDeterminismo(unittest.TestCase):
    """El warmup no cambia la semántica ni el determinismo."""

    def test_forward_identico_antes_y_despues(self) -> None:
        """Red.forward da lo mismo antes y después de precalentar."""
        red = Red([11, 6, 2])
        rng = np.random.default_rng(7)
        genoma = rng.normal(size=86)
        x = rng.normal(size=11)
        antes = red.forward(genoma, x)
        precalentar()
        despues = red.forward(genoma, x)
        np.testing.assert_array_equal(antes, despues)

    def test_episodio_identico_antes_y_despues(self) -> None:
        """Misma semilla -> misma aptitud y posición final, con o sin warmup."""
        env = Coches(pista=pista_monaco(), max_pasos=300)
        rng = np.random.default_rng(42)
        genoma = env.red.genoma_aleatorio(rng)
        res_antes = env.ejecutar_episodio(genoma, max_pasos=300, seed=42)
        pos_antes = (env.x, env.y)
        precalentar()
        res_despues = env.ejecutar_episodio(genoma, max_pasos=300, seed=42)
        pos_despues = (env.x, env.y)
        self.assertEqual(res_antes["aptitud"], res_despues["aptitud"])
        self.assertEqual(res_antes["pasos"], res_despues["pasos"])
        self.assertEqual(pos_antes, pos_despues)


if __name__ == "__main__":
    unittest.main()
