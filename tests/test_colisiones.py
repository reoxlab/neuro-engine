"""Pruebas de colisiones OBB: geometría SAT, muros en Coches y Carrera."""

import math
import unittest

import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.carrera import Carrera
from neuro_engine.colisiones import (
    ANCHO_AUTO,
    LARGO_AUTO,
    esquinas_obb,
    obb_choca_muros,
    obb_vs_obb,
    obb_vs_segmento,
)
from neuro_engine.pista import pista_por_defecto

# OBB de referencia para la geometría pura: 4 m x 2 m (semiejes 2 y 1).
LARGO_T: float = 4.0
ANCHO_T: float = 2.0


class TestEsquinasObb(unittest.TestCase):
    """Verifica las esquinas del OBB en ejes y rotado 90°."""

    def test_ejes_alineados(self) -> None:
        """Con rumbo 0 las esquinas son centro ± (2, 1) en el orden dado."""
        esq = esquinas_obb(10.0, 20.0, 0.0, LARGO_T, ANCHO_T)
        self.assertEqual(esq.shape, (4, 2))
        esperado = np.array(
            [[12.0, 21.0], [12.0, 19.0], [8.0, 19.0], [8.0, 21.0]]
        )
        np.testing.assert_allclose(esq, esperado, rtol=0, atol=1e-12)

    def test_rotado_90_grados(self) -> None:
        """Con rumbo 90° el largo queda en Y y el ancho en X."""
        esq = esquinas_obb(10.0, 20.0, math.pi / 2, LARGO_T, ANCHO_T)
        esperado = np.array(
            [[9.0, 22.0], [11.0, 22.0], [11.0, 18.0], [9.0, 18.0]]
        )
        np.testing.assert_allclose(esq, esperado, rtol=0, atol=1e-12)


class TestObbVsSegmento(unittest.TestCase):
    """SAT OBB vs segmento con geometría conocida."""

    def test_segmento_que_cruza(self) -> None:
        """Un segmento que atraviesa el OBB choca."""
        self.assertTrue(
            obb_vs_segmento(0.0, 0.0, 0.0, -5.0, 0.0, 5.0, 0.0, LARGO_T, ANCHO_T)
        )

    def test_segmento_lejos(self) -> None:
        """Un segmento a 5 m no toca el OBB."""
        self.assertFalse(
            obb_vs_segmento(0.0, 0.0, 0.0, 5.0, -5.0, 5.0, 5.0, LARGO_T, ANCHO_T)
        )

    def test_tangencia_cuenta_como_choque(self) -> None:
        """Un segmento tangente al borde (x = 2) choca."""
        self.assertTrue(
            obb_vs_segmento(0.0, 0.0, 0.0, 2.0, -5.0, 2.0, 5.0, LARGO_T, ANCHO_T)
        )

    def test_justo_fuera_no_choca(self) -> None:
        """Un segmento a 1 mm del borde no choca."""
        self.assertFalse(
            obb_vs_segmento(
                0.0, 0.0, 0.0, 2.001, -5.0, 2.001, 5.0, LARGO_T, ANCHO_T
            )
        )
        self.assertFalse(
            obb_vs_segmento(
                0.0, 0.0, 0.0, -5.0, 1.001, 5.0, 1.001, LARGO_T, ANCHO_T
            )
        )

    def test_extremo_dentro(self) -> None:
        """Un segmento con un extremo dentro del OBB choca."""
        self.assertTrue(
            obb_vs_segmento(0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, LARGO_T, ANCHO_T)
        )

    def test_paralelo_pegado_al_borde(self) -> None:
        """Segmento paralelo tangente al borde superior (y = 1) choca."""
        self.assertTrue(
            obb_vs_segmento(0.0, 0.0, 0.0, -5.0, 1.0, 5.0, 1.0, LARGO_T, ANCHO_T)
        )


class TestObbVsObb(unittest.TestCase):
    """SAT OBB vs OBB: solapados, separados, tangentes y rotados."""

    def test_mismo_centro(self) -> None:
        """Dos OBB en el mismo sitio se solapan."""
        self.assertTrue(
            obb_vs_obb(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )

    def test_separados(self) -> None:
        """Dos OBB a 10 m no se tocan."""
        self.assertFalse(
            obb_vs_obb(0.0, 0.0, 0.0, 10.0, 0.0, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )

    def test_tangentes(self) -> None:
        """Dos OBB con los bordes tocándose (centros a 4 m) chocan."""
        self.assertTrue(
            obb_vs_obb(0.0, 0.0, 0.0, 4.0, 0.0, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )

    def test_casi_tangentes_fuera(self) -> None:
        """Dos OBB a 4.001 m no se tocan."""
        self.assertFalse(
            obb_vs_obb(0.0, 0.0, 0.0, 4.001, 0.0, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )

    def test_rotado_45_solapado(self) -> None:
        """Un OBB rotado 45° a 2.5 m se solapa con el de referencia."""
        self.assertTrue(
            obb_vs_obb(
                0.0, 0.0, 0.0, 2.5, 0.0, math.pi / 4,
                LARGO_T, ANCHO_T, LARGO_T, ANCHO_T,
            )
        )

    def test_rotado_45_separado(self) -> None:
        """Un OBB rotado 45° a 6 m no se solapa con el de referencia."""
        self.assertFalse(
            obb_vs_obb(
                0.0, 0.0, 0.0, 6.0, 0.0, math.pi / 4,
                LARGO_T, ANCHO_T, LARGO_T, ANCHO_T,
            )
        )

    def test_lados_enfrentados(self) -> None:
        """Dos OBB en paralelo lateral (centros a 2 m en Y) se tocan en el borde."""
        self.assertTrue(
            obb_vs_obb(0.0, 0.0, 0.0, 0.0, 2.0, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )
        self.assertFalse(
            obb_vs_obb(0.0, 0.0, 0.0, 0.0, 2.001, 0.0, LARGO_T, ANCHO_T, LARGO_T, ANCHO_T)
        )


class TestObbChocaMuros(unittest.TestCase):
    """Chequeo OBB contra los segmentos de muro de la pista por defecto."""

    def test_centrado_no_toca(self) -> None:
        """El auto centrado en la recta no toca ningún muro."""
        pista = pista_por_defecto()
        segs = pista.muros()
        n = segs.shape[0] // 2
        _, _, idx = pista.proyectar(0.0, 0.0)
        self.assertFalse(obb_choca_muros(0.0, 0.0, 0.0, segs, n, idx, 10))

    def test_morro_al_muro(self) -> None:
        """Auto a 1 m del muro con el morro hacia él: el OBB toca el muro."""
        pista = pista_por_defecto()
        segs = pista.muros()
        n = segs.shape[0] // 2
        x, y, tang = pista.punto_en(30.0)
        # Lateral +5 (muro izquierdo a +6) con rumbo hacia el muro.
        cx, cy = x, y + 5.0
        _, _, idx = pista.proyectar(cx, cy)
        self.assertTrue(
            obb_choca_muros(cx, cy, tang + math.pi / 2, segs, n, idx, 10)
        )
        # En paralelo al muro a lateral 4.5 (borde a 5.5 < 6) no toca.
        cx2, cy2 = x, y + 4.5
        _, _, idx2 = pista.proyectar(cx2, cy2)
        self.assertFalse(obb_choca_muros(cx2, cy2, tang, segs, n, idx2, 10))


class TestCochesMurosObb(unittest.TestCase):
    """Integración del OBB en Coches.paso()."""

    def test_centrado_no_choca(self) -> None:
        """El auto centrado en la salida avanza sin chocar."""
        env = Coches()
        env.reset(seed=1)
        for _ in range(60):
            env.paso((0.0, env.v_min))
        self.assertFalse(env.chocado)

    def test_morro_al_muro_choca_aunque_el_centro_este_dentro(self) -> None:
        """El caso que la comprobación puntual no cazaba: centro dentro (lateral
        5 < 6) pero morro fuera (5 + 2.8 = 7.8 > 6) -> chocado."""
        env = Coches()
        env.reset(seed=1)
        _, _, tang = env.pista.punto_en(30.0)
        env.colocar_en(30.0, 5.0)
        env.rumbo = tang + math.pi / 2  # morro hacia el muro izquierdo
        # La comprobación puntual NO lo cazaría: el centro sigue dentro.
        self.assertFalse(env.pista.fuera_de_pista(env.x, env.y))
        env.paso((0.0, env.v_min))
        self.assertTrue(env.chocado)
        self.assertTrue(env.terminado())

    def test_paralelo_cerca_del_muro_no_choca(self) -> None:
        """En paralelo al muro a lateral 4.5 (borde a 5.5 < 6) no choca."""
        env = Coches()
        env.reset(seed=1)
        env.colocar_en(30.0, 4.5)
        env.paso((0.0, env.v_min))
        self.assertFalse(env.chocado)

    def test_horquilla_centrado_no_choca(self) -> None:
        """En plena horquilla (s = 180, radio 16 m) centrado no choca."""
        env = Coches()
        env.reset(seed=1)
        env.colocar_en(180.0, 0.0)
        for _ in range(30):
            env.paso((0.0, env.v_min))
        self.assertFalse(env.chocado)

    def test_cruce_de_meta_ventana_envuelve(self) -> None:
        """Junto a la línea de meta (s = L - 2) la ventana ±10 envuelve el
        índice sin error y el auto centrado no choca."""
        env = Coches()
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 2.0, 0.0)
        for _ in range(30):
            env.paso((0.0, env.v_min))
        self.assertFalse(env.chocado)


class TestChoqueEntreAutos(unittest.TestCase):
    """Registro de choque: velocidad, contador y penalización en aptitud."""

    def test_registrar_choque_pierde_mitad_velocidad(self) -> None:
        """Un choque: v *= 0.5, n_choques = 1 y aptitud −50."""
        env = Coches()
        env.reset(seed=1)
        env.s_total = 100.0
        env.v = 10.0
        self.assertAlmostEqual(env.aptitud(), 100.0, places=9)
        env.registrar_choque_entre_autos()
        self.assertAlmostEqual(env.v, 5.0, places=9)
        self.assertEqual(env.n_choques, 1)
        self.assertAlmostEqual(env.aptitud(), 50.0, places=9)
        self.assertEqual(env.telemetria()["n_choques"], 1)

    def test_telemetria_incluye_n_choques(self) -> None:
        """Un episodio corto expone n_choques = 0 en telemetría."""
        env = Coches(max_pasos=10)
        res = env.ejecutar_episodio(np.zeros(68), max_pasos=10, seed=5)
        self.assertIn("n_choques", res["telemetria"])
        self.assertEqual(res["telemetria"]["n_choques"], 0)


class TestCarrera(unittest.TestCase):
    """Carrera de 2 autos: choque frontal, carriles paralelos y determinismo."""

    def _genoma_recto(self) -> np.ndarray:
        """Genoma cero: steer 0 y v_target media (13.5 m/s)."""
        return np.zeros(68, dtype=np.float64)

    def test_parrilla_sin_solapes(self) -> None:
        """Al construir la carrera ningún par de OBB se solapa."""
        pista = pista_por_defecto()
        rng = np.random.default_rng(123)
        genomas = [rng.standard_normal(68) for _ in range(12)]
        carrera = Carrera(pista, genomas, semilla=3)
        for i in range(12):
            for j in range(i + 1, 12):
                ci, cj = carrera.coches[i], carrera.coches[j]
                self.assertFalse(
                    obb_vs_obb(
                        ci.x, ci.y, ci.rumbo, cj.x, cj.y, cj.rumbo,
                        LARGO_AUTO, ANCHO_AUTO, LARGO_AUTO, ANCHO_AUTO,
                    ),
                    f"autos {i} y {j} solapados en parrilla",
                )

    def test_choque_frontal(self) -> None:
        """Dos autos enfrentados: chocan, ambos pierden velocidad, n_choques = 1
        y la aptitud queda penalizada en 50 puntos exactos."""
        pista = pista_por_defecto()
        carrera = Carrera(
            pista, [self._genoma_recto(), self._genoma_recto()],
            max_pasos=400, semilla=3,
        )
        c0, c1 = carrera.coches
        _, _, tang = pista.punto_en(100.0)
        c0.colocar_en(100.0, 0.0)
        c1.colocar_en(106.0, 0.0)
        c1.rumbo = tang + math.pi  # enfrentado a c0
        for _ in range(400):
            v_prev = (c0.v, c1.v)
            carrera.paso()
            if c0.n_choques == 1 and c1.n_choques == 1:
                self.assertLess(c0.v, v_prev[0])
                self.assertLess(c1.v, v_prev[1])
                break
        else:
            self.fail("los autos no chocaron en 400 pasos")
        # El contacto continuo cuenta como un solo choque.
        for _ in range(60):
            carrera.paso()
        self.assertEqual(c0.n_choques, 1)
        self.assertEqual(c1.n_choques, 1)
        for c in (c0, c1):
            self.assertAlmostEqual(
                c.aptitud(),
                c.s_total + 500.0 * c.vueltas - 50.0 * c.n_choques,
                places=9,
            )

    def test_solape_en_box_no_cuenta_como_choque(self) -> None:
        """Comprueba que el solape con un auto en parada no altera el contacto.

        Al salir de la parada, el mismo solape en el carril cuenta una vez.
        La prueba usa los dos autos de la carrera y devuelve None.
        """
        genoma = self._genoma_recto()
        carrera = Carrera(pista_por_defecto(), [genoma, genoma], pits_activo=True)
        parado, movil = carrera.coches
        for coche in carrera.coches:
            coche.colocar_en(100.0, 0.0)
            coche.en_pits = True
        parado.en_parada = True
        movil.v = 10.0

        carrera._resolver_choques()
        self.assertEqual([c.n_choques for c in carrera.coches], [0, 0])
        self.assertEqual(movil.v, 10.0)

        parado.en_parada = False
        carrera._resolver_choques()
        carrera._resolver_choques()
        self.assertEqual([c.n_choques for c in carrera.coches], [1, 1])
        self.assertEqual(movil.v, 5.0)

    def test_carriles_paralelos_no_chocan(self) -> None:
        """Dos autos en carriles paralelos (separación lateral 4.4 m) no chocan."""
        pista = pista_por_defecto()
        carrera = Carrera(
            pista, [self._genoma_recto(), self._genoma_recto()],
            max_pasos=60, semilla=3,
        )
        c0, c1 = carrera.coches
        c0.colocar_en(100.0, -2.2)
        c1.colocar_en(100.0, 2.2)
        for _ in range(60):
            carrera.paso()
        self.assertEqual(c0.n_choques, 0)
        self.assertEqual(c1.n_choques, 0)
        self.assertFalse(c0.chocado)
        self.assertFalse(c1.chocado)

    def test_determinismo(self) -> None:
        """Dos carreras con los mismos genomas dan la misma trayectoria exacta."""
        pista = pista_por_defecto()
        genomas = [self._genoma_recto() for _ in range(3)]

        def correr() -> list[tuple[float, float, float, float, int]]:
            carrera = Carrera(pista, genomas, max_pasos=200, semilla=7)
            for _ in range(200):
                carrera.paso()
            return [
                (c.x, c.y, c.rumbo, c.s_total, c.n_choques)
                for c in carrera.coches
            ]

        self.assertEqual(correr(), correr())


if __name__ == "__main__":
    unittest.main()
