"""Pruebas unitarias para intersección de rayos 2D (neuro_engine.rayos)."""

import math
import unittest
import numpy as np

from neuro_engine.ambientes.naves import rayo_circulo
from neuro_engine.pista import pista_por_defecto
from neuro_engine.registro_pistas import ORDEN_CALENDARIO, pista_por_nombre
from neuro_engine.rayos import (
    EPS_SPHERE_TRACING,
    MAX_PASOS_SPHERE_TRACING,
    rayo_segmento,
    rayo_sphere_tracing_jit,
    rayos_distancia,
    rayos_sphere_tracing,
    rayos_sphere_tracing_jit,
    sdf_pista_jit,
    segmentos_desde_polilinea,
)


class TestRayoSegmento(unittest.TestCase):
    """Verifica intersecciones exactas y casos degenerados de rayo_segmento."""

    def test_impacto_perpendicular(self) -> None:
        """Un rayo hacia +X impacta en x=5 a distancia exacta 5.0."""
        dist = rayo_segmento(0.0, 0.0, 1.0, 0.0, 5.0, -1.0, 5.0, 1.0)
        self.assertAlmostEqual(float(dist), 5.0, places=9)

    def test_paralelo_desplazado_sin_impacto(self) -> None:
        """Un rayo paralelo al segmento devuelve infinito."""
        dist = rayo_segmento(0.0, 0.0, 0.0, 1.0, 2.0, -1.0, 2.0, 1.0)
        self.assertTrue(math.isinf(float(dist)))

    def test_segmento_detras_del_origen(self) -> None:
        """Un segmento detrás de la dirección del rayo devuelve infinito."""
        dist = rayo_segmento(0.0, 0.0, -1.0, 0.0, 5.0, -1.0, 5.0, 1.0)
        self.assertTrue(math.isinf(float(dist)))

    def test_impacto_diagonal_45_grados(self) -> None:
        """Un rayo unitario a 45 grados toca x=2 en (2, 2) a distancia 2*sqrt(2)."""
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        dist = rayo_segmento(0.0, 0.0, inv_sqrt2, inv_sqrt2, 2.0, 0.0, 2.0, 4.0)
        esperado = 2.0 * math.sqrt(2.0)
        self.assertAlmostEqual(float(dist), esperado, places=9)

    def test_impacto_en_vertice_exacto_u0_y_u1(self) -> None:
        """Un rayo que impacta exactamente en u=0 o u=1 devuelve la distancia exacta."""
        # Impacto en el primer extremo (u = 0) en (5, 0).
        dist_u0 = rayo_segmento(0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 5.0, 3.0)
        self.assertAlmostEqual(float(dist_u0), 5.0, places=9)

        # Impacto en el segundo extremo (u = 1) en (5, 0).
        dist_u1 = rayo_segmento(0.0, 0.0, 1.0, 0.0, 5.0, -3.0, 5.0, 0.0)
        self.assertAlmostEqual(float(dist_u1), 5.0, places=9)

    def test_segmento_largo_casi_paralelo_devuelve_infinito(self) -> None:
        """Un segmento de 1e6 m casi paralelo al rayo se clasifica como paralelo (inf)."""
        # Desviación angular 1e-13 rad -> |denom| ~ 1e-7 < 1e-12 * 1e6 = 1e-6.
        ang = 1e-13
        dx = math.cos(ang)
        dy = math.sin(ang)
        dist = rayo_segmento(0.0, 1.0, dx, dy, 0.0, 0.0, 1e6, 0.0)
        self.assertTrue(math.isinf(float(dist)))


class TestRayoCirculo(unittest.TestCase):
    """Verifica la intersección exacta rayo-círculo de naves."""

    def test_origen_dentro_del_circulo_devuelve_cero(self) -> None:
        """Un rayo cuyo origen está dentro del círculo devuelve 0.0."""
        dist = rayo_circulo(0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        self.assertEqual(float(dist), 0.0)

    def test_rayo_tangente_devuelve_distancia_de_tangencia(self) -> None:
        """Un rayo tangente a un círculo de radio 2 centrado en (5, 2) impacta a d=5."""
        dist = rayo_circulo(0.0, 0.0, 1.0, 0.0, 5.0, 2.0, 2.0)
        self.assertAlmostEqual(float(dist), 5.0, places=9)

    def test_rayo_sin_impacto_devuelve_infinito(self) -> None:
        """Un rayo que pasa fuera del círculo devuelve infinito."""
        dist = rayo_circulo(0.0, 0.0, 1.0, 0.0, 5.0, 4.0, 2.0)
        self.assertTrue(math.isinf(float(dist)))


class TestRayosDistancia(unittest.TestCase):
    """Verifica el cálculo por lotes de distancias con truncado a r_max."""

    def test_dos_rayos_un_segmento(self) -> None:
        """Rayo a 0 rad detecta x=5 y rayo a pi/2 trunca en r_max=10.0."""
        angulos = np.array([0.0, math.pi / 2.0], dtype=np.float64)
        segmentos = np.array([[5.0, -1.0, 5.0, 1.0]], dtype=np.float64)
        r_max = 10.0

        distancias = rayos_distancia(0.0, 0.0, angulos, segmentos, r_max)

        self.assertEqual(distancias.shape, (2,))
        self.assertAlmostEqual(float(distancias[0]), 5.0, places=9)
        self.assertAlmostEqual(float(distancias[1]), r_max, places=9)


class TestSegmentosDesdePolilinea(unittest.TestCase):
    """Verifica la conversión de polilíneas abiertas y cerradas a segmentos."""

    def test_triangulo_cerrado_y_abierto(self) -> None:
        """Un triángulo de 3 puntos produce 3 segmentos cerrado y 2 abierto."""
        triangulo = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            dtype=np.float64,
        )

        segs_cerrado = segmentos_desde_polilinea(triangulo, cerrado=True)
        segs_abierto = segmentos_desde_polilinea(triangulo, cerrado=False)

        self.assertEqual(segs_cerrado.shape, (3, 4))
        self.assertEqual(segs_abierto.shape, (2, 4))


class TestSdfPista(unittest.TestCase):
    """Verifica la SDF segura ``margen - dist(p, centro)`` de la pista."""

    def test_margen_precalculado_monaco_y_defecto(self) -> None:
        """sdf_margen = semiancho * cos(phi_max / 2) en ambas pistas."""
        monaco = pista_por_nombre("monaco")
        self.assertAlmostEqual(
            monaco.sdf_margen, 5.0 * math.cos(math.radians(2.5)), places=9
        )
        defecto = pista_por_defecto()
        self.assertAlmostEqual(
            defecto.sdf_margen, 6.0 * math.cos(math.radians(3.0)), places=9
        )

    def test_sobre_la_linea_central_da_margen(self) -> None:
        """Sobre la línea central la SDF vale exactamente el margen."""
        pista = pista_por_nombre("monaco")
        for s in (0.0, 100.0, 250.5, 594.0):
            x, y, _ = pista.punto_en(s)
            sdf, _ = sdf_pista_jit(x, y, pista.centro, pista.sdf_margen)
            self.assertAlmostEqual(float(sdf), pista.sdf_margen, places=9)

    def test_sobre_el_muro_da_cero(self) -> None:
        """Sobre un vértice de muro la SDF está en [-(semi-m), 0].

        El muro más cercano a la línea central está a distancia ``margen``
        (vértice del lado INTERIOR de un giro) y el más lejano a
        ``semiancho`` (vértice del lado EXTERIOR: el pie de la
        perpendicular cae fuera del segmento y el punto más cercano es el
        propio vértice, a ``semiancho``). El mínimo sobre todos los
        vértices es 0 (hay vértices interiores) y ninguno es positivo: la
        SDF nunca dice que un punto de muro está más lejos de lo que está.
        """
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        holgura = pista.semiancho - pista.sdf_margen
        sdfs = []
        for k in range(muros.shape[0]):
            sdf, _ = sdf_pista_jit(
                float(muros[k, 0]), float(muros[k, 1]),
                pista.centro, pista.sdf_margen,
            )
            sdfs.append(float(sdf))
        for sdf in sdfs:
            self.assertLessEqual(sdf, 1e-9)
            self.assertGreaterEqual(sdf, -holgura - 1e-9)
        self.assertAlmostEqual(max(sdfs), 0.0, places=6)

    def test_sdf_es_cota_inferior_de_la_distancia_a_muros(self) -> None:
        """sdf(p) <= distancia real al muro más cercano (seguridad)."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        rng = np.random.default_rng(11)
        xs = rng.uniform(-70.0, 70.0, size=100)
        ys = rng.uniform(-70.0, 70.0, size=100)
        for px, py in zip(xs, ys):
            sdf, _ = sdf_pista_jit(
                float(px), float(py), pista.centro, pista.sdf_margen
            )
            d_muro = _dist_punto_segmentos(float(px), float(py), muros)
            self.assertLessEqual(float(sdf), d_muro + 1e-9)

    def test_sdf_negativa_lejos_de_la_pista(self) -> None:
        """Lejos de la pista la SDF es negativa (fuera del tubo seguro)."""
        pista = pista_por_nombre("monaco")
        sdf, _ = sdf_pista_jit(500.0, 500.0, pista.centro, pista.sdf_margen)
        self.assertLess(float(sdf), 0.0)


    def test_sdf_margen_es_distancia_minima_centro_muro_24_pistas(self) -> None:
        """min dist centro-muro (segmento-segmento) == sdf_margen, 25 pistas.

        La seguridad de la SDF exige segmentos, no solo vértices: el
        mínimo se toma sobre los 4 conjuntos punto-segmento (extremos
        de muro contra la línea central y extremos de centro contra
        los muros); centro y muros no se cruzan, así que ese mínimo es
        la distancia segmento-segmento. Protocolo de la revisión
        independiente (2026-11-30): discrepancia <= 5.3e-14 m en las
        25 pistas; aquí se exige <= 1e-9 m.
        """
        pistas = [("defecto", pista_por_defecto())]
        for nombre in ORDEN_CALENDARIO:
            pistas.append((nombre, pista_por_nombre(nombre)))
        for nombre, pista in pistas:
            muros = pista.muros()
            centro_segs = segmentos_desde_polilinea(pista.centro, cerrado=True)
            d_min = np.inf
            for seg_set, pts in (
                (centro_segs, muros[:, :2]),
                (centro_segs, muros[:, 2:]),
                (muros, pista.centro),
            ):
                for px, py in pts:
                    d_min = min(
                        d_min,
                        _dist_punto_segmentos(float(px), float(py), seg_set),
                    )
            self.assertLessEqual(
                abs(float(d_min) - pista.sdf_margen), 1e-9,
                f"{nombre}: min dist centro-muro {d_min} != sdf_margen "
                f"{pista.sdf_margen}",
            )


def _dist_punto_segmentos(px: float, py: float, segmentos: np.ndarray) -> float:
    """Distancia mínima de un punto a un conjunto de segmentos (test)."""
    x1 = segmentos[:, 0]
    y1 = segmentos[:, 1]
    x2 = segmentos[:, 2]
    y2 = segmentos[:, 3]
    vx = x2 - x1
    vy = y2 - y1
    l2 = vx * vx + vy * vy
    l2 = np.where(l2 == 0.0, 1.0, l2)
    t = ((px - x1) * vx + (py - y1) * vy) / l2
    t = np.clip(t, 0.0, 1.0)
    qx = px - (x1 + t * vx)
    qy = py - (y1 + t * vy)
    return float(np.min(np.sqrt(qx * qx + qy * qy)))


class TestRayoSphereTracing(unittest.TestCase):
    """Sphere tracing de un rayo: igual que la intersección directa."""

    def test_igual_directa_monaco_posiciones_realistas(self) -> None:
        """300 orígenes realistas en Mónaco: 7 rayos idénticos a directa.

        Con la verificación local del impacto, el sphere tracing es exacto
        a efectos prácticos (no bit-idéntico): máxima discrepancia
        7.6e-13 m (< 1e-9) en 252000 rayos medidos en las 24 pistas F1
        (2026-11-30; reproducible: tests/medir_252000_rayos.py). Los
        rayos que caen al fallback directo también son exactos.
        """
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        angulos = np.deg2rad(
            np.array([-85.0, -50.0, -22.0, 0.0, 22.0, 50.0, 85.0])
        )
        rng = np.random.default_rng(7)
        n_fb = 0
        for _ in range(300):
            px, py, tang = pista.punto_en(
                float(rng.uniform(0.0, pista.longitud_total))
            )
            nx, ny = -np.sin(tang), np.cos(tang)
            lat = rng.uniform(-4.5, 4.5)
            ox, oy = px + lat * nx, py + lat * ny
            rumbo = tang + rng.uniform(-0.3, 0.3)
            for ang in angulos:
                t, _, fb = rayo_sphere_tracing_jit(
                    ox, oy, math.cos(rumbo + ang), math.sin(rumbo + ang),
                    pista.centro, pista.sdf_margen, muros, 35.0,
                    EPS_SPHERE_TRACING, MAX_PASOS_SPHERE_TRACING,
                )
                esperado = rayo_segmento_directo_min(
                    ox, oy, rumbo + ang, muros, 35.0
                )
                self.assertAlmostEqual(float(t), float(esperado), places=9)
                n_fb += 1 if fb else 0
        # Los fallbacks (rayos rasantes) son raros en posiciones realistas.
        self.assertLess(n_fb, 2100 * 0.01)

    def test_fallback_forzado_con_max_pasos_1(self) -> None:
        """Con max_pasos=1 el rayo cae al fallback y es exacto."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        x, y, tang = pista.punto_en(100.0)
        t, n_pasos, fb = rayo_sphere_tracing_jit(
            x, y, math.cos(tang), math.sin(tang),
            pista.centro, pista.sdf_margen, muros, 35.0,
            EPS_SPHERE_TRACING, 1,
        )
        self.assertTrue(fb)
        # Pasos reales (m1): con cap 1 se marchó 1 paso, no 96.
        self.assertEqual(int(n_pasos), 1)
        esperado = rayo_segmento_directo_min(x, y, tang, muros, 35.0)
        self.assertAlmostEqual(float(t), float(esperado), places=9)

    def test_origen_fuera_del_tubo_cae_a_directa(self) -> None:
        """Origen fuera del tubo seguro: fallback inmediato y exacto."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        t, n_pasos, fb = rayo_sphere_tracing_jit(
            500.0, 500.0, 1.0, 0.0,
            pista.centro, pista.sdf_margen, muros, 35.0,
            EPS_SPHERE_TRACING, MAX_PASOS_SPHERE_TRACING,
        )
        self.assertTrue(fb)
        # Pasos reales (m1): origen fuera del tubo, 0 pasos marchados.
        self.assertEqual(int(n_pasos), 0)
        self.assertAlmostEqual(float(t), 35.0, places=9)

    def test_truncado_a_r_max(self) -> None:
        """Rayo largo por la recta: ambos métodos truncan a r_max."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        x, y, tang = pista.punto_en(0.0)
        t, _, fb = rayo_sphere_tracing_jit(
            x, y, math.cos(tang), math.sin(tang),
            pista.centro, pista.sdf_margen, muros, 5.0,
            EPS_SPHERE_TRACING, MAX_PASOS_SPHERE_TRACING,
        )
        self.assertAlmostEqual(float(t), 5.0, places=9)
        self.assertFalse(fb)


def rayo_segmento_directo_min(
    ox: float, oy: float, ang: float, segmentos: np.ndarray, r_max: float
) -> float:
    """Distancia directa mínima de un rayo contra los segmentos (test)."""
    dx, dy = math.cos(ang), math.sin(ang)
    d_min = float(r_max)
    for j in range(segmentos.shape[0]):
        t = rayo_segmento(
            ox, oy, dx, dy,
            segmentos[j, 0], segmentos[j, 1],
            segmentos[j, 2], segmentos[j, 3],
        )
        if t < d_min:
            d_min = float(t)
    return d_min


class TestRayosSphereTracing(unittest.TestCase):
    """Envoltorio por lotes: igual que rayos_distancia, con estadísticas."""

    def test_wrapper_igual_directa_y_stats(self) -> None:
        """7 rayos en Mónaco: idénticos a directa; stats relleno."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        angulos = np.deg2rad(
            np.array([-85.0, -50.0, -22.0, 0.0, 22.0, 50.0, 85.0])
        )
        x, y, tang = pista.punto_en(200.0)
        stats: dict = {}
        distancias = rayos_sphere_tracing(
            x, y, tang + angulos, pista.centro, pista.sdf_margen,
            muros, 35.0, stats=stats,
        )
        esperado = rayos_distancia(
            x, y, tang + angulos, muros, 35.0
        )
        np.testing.assert_allclose(distancias, esperado, rtol=0, atol=1e-9)
        self.assertEqual(stats["rayos"], 7)
        self.assertEqual(stats["fallbacks"], 0)
        self.assertGreater(stats["pasos"], 0)

    def test_wrapper_stats_con_fallbacks(self) -> None:
        """Con max_pasos=1 todos los rayos caen al fallback (stats=7)."""
        pista = pista_por_nombre("monaco")
        muros = pista.muros()
        angulos = np.deg2rad(
            np.array([-85.0, -50.0, -22.0, 0.0, 22.0, 50.0, 85.0])
        )
        x, y, tang = pista.punto_en(200.0)
        stats: dict = {}
        distancias = rayos_sphere_tracing(
            x, y, tang + angulos, pista.centro, pista.sdf_margen,
            muros, 35.0, max_pasos=1, stats=stats,
        )
        esperado = rayos_distancia(
            x, y, tang + angulos, muros, 35.0
        )
        np.testing.assert_allclose(distancias, esperado, rtol=0, atol=1e-9)
        self.assertEqual(stats["fallbacks"], 7)


if __name__ == "__main__":
    unittest.main()
