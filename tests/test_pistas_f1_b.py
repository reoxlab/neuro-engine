"""Pruebas unitarias para las 8 pistas F1 del lote B
(neuro_engine.pistas_f1_b): Austria, Gran Bretaña, Bélgica, Hungría,
Países Bajos, Italia, Madrid y Azerbaiyán.

Replica los invariantes de tests/test_pista.py para Mónaco: lazo
cerrado, longitud a escala 0.17816, radio mínimo de giro, ausencia de
autointersecciones, muros sin colapsar, separación entre piernas y
atributo curvas_<clave> con el número de curvas declarado. Añade las
pruebas del registro (vueltas por pista y distancia de carrera
300-315 km) y de la constante global VUELTAS_CORTO.

Nota: curvas_<clave> lista exactamente las curvas declaradas (la
recta principal no es un hito), por eso el primer s es > 0.
"""

import unittest

import numpy as np

from neuro_engine.pistas_f1_b import ESCALA, REGISTRO_PISTAS, VUELTAS_CORTO


def _cruces_propios(polilinea: np.ndarray) -> list[tuple[int, int]]:
    """Pares de segmentos no adyacentes que se cruzan propiamente.

    Copia de tests/test_pista.py: la polilínea se trata como circuito
    cerrado. Solo se detectan cruces propios (signos de orientación
    opuestos en ambos lados); contactos en vértices compartidos o
    solapamientos colineales no cuentan.
    """
    n = len(polilinea)
    a = polilinea
    b = np.roll(polilinea, -1, axis=0)
    cruces: list[tuple[int, int]] = []
    for i in range(n):
        p1, p2 = a[i], b[i]
        d1 = (b[:, 0] - a[:, 0]) * (p1[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p1[0] - a[:, 0])
        d2 = (b[:, 0] - a[:, 0]) * (p2[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p2[0] - a[:, 0])
        d3 = (p2[0] - p1[0]) * (a[:, 1] - p1[1]) - (p2[1] - p1[1]) * (a[:, 0] - p1[0])
        d4 = (p2[0] - p1[0]) * (b[:, 1] - p1[1]) - (p2[1] - p1[1]) * (b[:, 0] - p1[0])
        candidatos = ((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))
        for k in np.nonzero(candidatos)[0]:
            k = int(k)
            if k <= i:
                continue
            if k in ((i - 1) % n, (i + 1) % n):
                continue
            if i == 0 and k == n - 1:
                continue
            cruces.append((i, k))
    return cruces


def _cruces_entre(poli_a: np.ndarray, poli_b: np.ndarray) -> list[tuple[int, int]]:
    """Pares de segmentos de dos polilíneas cerradas que se cruzan propiamente."""
    na, nb = len(poli_a), len(poli_b)
    aa = poli_a
    ba = np.roll(poli_a, -1, axis=0)
    ab = poli_b
    bb = np.roll(poli_b, -1, axis=0)
    cruces: list[tuple[int, int]] = []
    for i in range(na):
        p1, p2 = aa[i], ba[i]
        d1 = (bb[:, 0] - ab[:, 0]) * (p1[1] - ab[:, 1]) - (bb[:, 1] - ab[:, 1]) * (p1[0] - ab[:, 0])
        d2 = (bb[:, 0] - ab[:, 0]) * (p2[1] - ab[:, 1]) - (bb[:, 1] - ab[:, 1]) * (p2[0] - ab[:, 0])
        d3 = (p2[0] - p1[0]) * (ab[:, 1] - p1[1]) - (p2[1] - p1[1]) * (ab[:, 0] - p1[0])
        d4 = (p2[0] - p1[0]) * (bb[:, 1] - p1[1]) - (p2[1] - p1[1]) * (bb[:, 0] - p1[0])
        candidatos = ((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))
        for k in np.nonzero(candidatos)[0]:
            cruces.append((i, int(k)))
    return cruces


def _radio_minimo(centro: np.ndarray) -> float:
    """Radio mínimo de giro: circunradio del triángulo de cada vértice
    con sus dos vecinos (la polilínea se trata como circuito cerrado).
    Los vértices casi colineales se ignoran."""
    n = len(centro)
    rmin = float("inf")
    for i in range(n):
        a, b, c = centro[i - 1], centro[i], centro[(i + 1) % n]
        ab, bc, ca = b - a, c - b, a - c
        lab, lbc, lca = np.hypot(*ab), np.hypot(*bc), np.hypot(*ca)
        area2 = abs(ab[0] * ca[1] - ab[1] * ca[0])
        if area2 < 1e-9 or lab * lbc * lca == 0:
            continue
        r = lab * lbc * lca / (2 * area2)
        if r < rmin:
            rmin = r
    return rmin


CLAVES_ESPERADAS = {
    "austria",
    "gran-bretana",
    "belgica",
    "hungria",
    "paises-bajos",
    "italia",
    "madrid",
    "azerbaiyan",
}


class TestRegistroPistasF1B(unittest.TestCase):
    """Verifica el contenido de REGISTRO_PISTAS y VUELTAS_CORTO."""

    def test_claves_y_campos(self) -> None:
        """Las 8 claves exactas y los 6 campos por entrada."""
        self.assertEqual(set(REGISTRO_PISTAS), CLAVES_ESPERADAS)
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                self.assertEqual(
                    set(reg),
                    {"nombre", "pais", "longitud_real_m", "curvas", "vueltas", "constructor"},
                )
                self.assertIsInstance(reg["nombre"], str)
                self.assertIsInstance(reg["pais"], str)
                self.assertIsInstance(reg["longitud_real_m"], int)
                self.assertGreater(reg["longitud_real_m"], 0)
                self.assertIsInstance(reg["curvas"], int)
                self.assertGreater(reg["curvas"], 0)
                self.assertIsInstance(reg["vueltas"], int)
                self.assertGreater(reg["vueltas"], 0)
                self.assertTrue(callable(reg["constructor"]))
                # La constante de formato corto NO va en el registro.
                self.assertNotIn("vueltas_corto", reg)

    def test_vueltas_distancia_carrera(self) -> None:
        """vueltas x longitud_real_m está entre 300 y 315 km (~305 km)."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                distancia_km = reg["vueltas"] * reg["longitud_real_m"] / 1000.0
                self.assertGreaterEqual(distancia_km, 300.0)
                self.assertLessEqual(distancia_km, 315.0)

    def test_vueltas_corto_global(self) -> None:
        """El formato corto de 10 vueltas es una constante global."""
        self.assertEqual(VUELTAS_CORTO, 10)


class TestPistasF1B(unittest.TestCase):
    """Verifica invariantes geométricos de las 8 pistas del lote B."""

    def test_cierre(self) -> None:
        """Lazo cerrado: error de cierre < 1e-6 m y punto_en(0) == punto_en(L)."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                self.assertLess(pista.cierre_m, 1e-6)
                x0, y0, _ = pista.punto_en(0.0)
                xL, yL, _ = pista.punto_en(pista.longitud_total)
                self.assertAlmostEqual(x0, xL, places=9)
                self.assertAlmostEqual(y0, yL, places=9)

    def test_longitud(self) -> None:
        """Longitud total dentro de ±5% de longitud_real x 0.17816."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                objetivo = reg["longitud_real_m"] * ESCALA
                self.assertAlmostEqual(pista.longitud_total, objetivo, delta=0.05 * objetivo)

    def test_radio_minimo(self) -> None:
        """Radio mínimo de giro >= 10 m (y mayor que el semiancho)."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                rmin = _radio_minimo(pista.centro)
                self.assertGreaterEqual(rmin, 10.0)
                self.assertGreater(rmin, pista.semiancho)

    def test_sin_autointerseccion_centro(self) -> None:
        """Ningún par de segmentos no adyacentes de la línea central se cruza."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                self.assertEqual(_cruces_propios(pista.centro), [])

    def test_muros_forma_y_hueco(self) -> None:
        """muros() (2n, 4), sin autointersección ni cruces, hueco mínimo > 8 m."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                n = len(pista.centro)
                muros = pista.muros()
                self.assertEqual(muros.shape, (2 * n, 4))
                borde_izq = muros[:n, 0:2]
                borde_der = muros[n:, 0:2]
                self.assertEqual(_cruces_propios(borde_izq), [])
                self.assertEqual(_cruces_propios(borde_der), [])
                self.assertEqual(_cruces_entre(borde_izq, borde_der), [])
                hueco = np.hypot(
                    borde_izq[:, 0] - borde_der[:, 0], borde_izq[:, 1] - borde_der[:, 1]
                )
                self.assertGreater(float(np.min(hueco)), 8.0)

    def test_vertices(self) -> None:
        """Al menos 8 vértices en la línea central."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                self.assertGreaterEqual(len(pista.centro), 8)

    def test_curvas(self) -> None:
        """curvas_<clave> con el nº de curvas declarado, s crecientes en [0, L)."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                attr = "curvas_" + clave.replace("-", "_")
                hitos = getattr(pista, attr)
                self.assertEqual(len(hitos), reg["curvas"])
                ss = [s for _, s in hitos]
                self.assertTrue(all(0.0 <= s < pista.longitud_total for s in ss))
                self.assertTrue(all(b > a for a, b in zip(ss, ss[1:])))

    def test_separacion_entre_piernas(self) -> None:
        """Dos piernas del circuito separadas >30 m en arco distan >12 m."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                longitud = pista.longitud_total
                ac = pista.acumulado[:-1]
                d_arco = np.abs(ac[:, None] - ac[None, :])
                d_arco = np.minimum(d_arco, longitud - d_arco)
                dist = np.hypot(
                    pista.centro[:, 0][:, None] - pista.centro[:, 0][None, :],
                    pista.centro[:, 1][:, None] - pista.centro[:, 1][None, :],
                )
                self.assertGreater(float(np.min(dist[d_arco > 30.0])), 12.0)

    def test_determinismo_y_semiancho(self) -> None:
        """Dos llamadas dan la misma polilínea; el semiancho no mueve el centro."""
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                pista = reg["constructor"]()
                otra = reg["constructor"]()
                self.assertTrue(np.array_equal(otra.centro, pista.centro))
                self.assertEqual(otra.longitud_total, pista.longitud_total)
                attr = "curvas_" + clave.replace("-", "_")
                self.assertEqual(getattr(otra, attr), getattr(pista, attr))
                estrecha = reg["constructor"](semiancho=4.0)
                self.assertTrue(np.array_equal(estrecha.centro, pista.centro))
                self.assertEqual(estrecha.semiancho, 4.0)


if __name__ == "__main__":
    unittest.main()
