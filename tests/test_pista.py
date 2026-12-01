"""Pruebas unitarias para geometría y validaciones de la pista (neuro_engine.pista)."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from neuro_engine.pista import Pista, pista_monaco, pista_por_defecto


def _cruces_propios(polilinea: np.ndarray) -> list[tuple[int, int]]:
    """Pares de segmentos no adyacentes que se cruzan propiamente.

    La polilínea se trata como circuito cerrado. Solo se detectan cruces
    propios (signos de orientación opuestos en ambos lados); contactos
    en vértices compartidos o solapamientos colineales no cuentan.
    """
    n = len(polilinea)
    a = polilinea
    b = np.roll(polilinea, -1, axis=0)
    cruces: list[tuple[int, int]] = []
    for i in range(n):
        p1, p2 = a[i], b[i]
        # orient(p3, p4, p1) y orient(p3, p4, p2) para todos los k.
        d1 = (b[:, 0] - a[:, 0]) * (p1[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p1[0] - a[:, 0])
        d2 = (b[:, 0] - a[:, 0]) * (p2[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p2[0] - a[:, 0])
        # orient(p1, p2, p3) y orient(p1, p2, p4) para todos los k.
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


class TestPistaPorDefecto(unittest.TestCase):
    """Verifica invariantes geométricas de pista_por_defecto()."""

    def test_geometria_pista_por_defecto(self) -> None:
        """Comprueba 131 vértices, longitud 411.04±0.05 m, cierre, giros y segmentos."""
        pista = pista_por_defecto()

        self.assertEqual(pista.centro.shape, (131, 2))
        self.assertAlmostEqual(pista.longitud_total, 411.04, delta=0.05)

        x0, y0, _ = pista.punto_en(0.0)
        xL, yL, _ = pista.punto_en(pista.longitud_total)
        self.assertAlmostEqual(x0, xL, places=9)
        self.assertAlmostEqual(y0, yL, places=9)

        diffs = np.roll(pista.centro, -1, axis=0) - pista.centro
        longitudes = np.hypot(diffs[:, 0], diffs[:, 1])
        self.assertGreaterEqual(float(np.min(longitudes)), 1.0)
        self.assertLessEqual(float(np.max(longitudes)), 6.0)

        tangentes = diffs / longitudes[:, np.newaxis]
        tangentes_prev = np.roll(tangentes, 1, axis=0)
        cos_ang = np.clip(np.sum(tangentes_prev * tangentes, axis=1), -1.0, 1.0)
        giros_deg = np.rad2deg(np.arccos(cos_ang))
        self.assertLessEqual(float(np.max(giros_deg)), 6.5)


class TestPistaValidaciones(unittest.TestCase):
    """Verifica mensajes de validación en la construcción de Pista."""

    def test_error_menos_de_dos_vertices(self) -> None:
        """Una polilínea con < 2 vértices indica que se requieren al menos 2 antes de limpiar."""
        with self.assertRaises(ValueError) as ctx:
            Pista([[0.0, 0.0]])
        self.assertIn("2 vértices", str(ctx.exception))


class TestPistaMonaco(unittest.TestCase):
    """Verifica invariantes geométricas de pista_monaco()."""

    def test_geometria_monaco(self) -> None:
        """Comprueba 326 vértices, longitud 594.51±0.05 m, cierre, giros y segmentos."""
        pista = pista_monaco()

        self.assertEqual(pista.centro.shape, (326, 2))
        self.assertAlmostEqual(pista.longitud_total, 594.51, delta=0.05)
        self.assertEqual(pista.semiancho, 5.0)

        x0, y0, _ = pista.punto_en(0.0)
        xL, yL, _ = pista.punto_en(pista.longitud_total)
        self.assertAlmostEqual(x0, xL, places=9)
        self.assertAlmostEqual(y0, yL, places=9)

        diffs = np.roll(pista.centro, -1, axis=0) - pista.centro
        longitudes = np.hypot(diffs[:, 0], diffs[:, 1])
        # Cota inferior 0.8 m (no 1.0 m como en la pista por defecto): la
        # horquilla R=11 muestreada cada 5° da cuerdas de 0.96 m.
        self.assertGreaterEqual(float(np.min(longitudes)), 0.8)
        self.assertLessEqual(float(np.max(longitudes)), 6.0)

        tangentes = diffs / longitudes[:, np.newaxis]
        tangentes_prev = np.roll(tangentes, 1, axis=0)
        cos_ang = np.clip(np.sum(tangentes_prev * tangentes, axis=1), -1.0, 1.0)
        giros_deg = np.rad2deg(np.arccos(cos_ang))
        self.assertLessEqual(float(np.max(giros_deg)), 6.5)

    def test_determinismo_y_semiancho(self) -> None:
        """Dos llamadas dan la misma polilínea; el semiancho no mueve el centro."""
        a = pista_monaco()
        b = pista_monaco()
        self.assertTrue(np.array_equal(a.centro, b.centro))
        self.assertEqual(a.longitud_total, b.longitud_total)
        self.assertEqual(a.curvas_monaco, b.curvas_monaco)

        estrecha = pista_monaco(semiancho=4.0)
        self.assertTrue(np.array_equal(estrecha.centro, a.centro))
        self.assertEqual(estrecha.semiancho, 4.0)
        self.assertEqual(estrecha.muros().shape, a.muros().shape)

    def test_sin_autointerseccion_centro(self) -> None:
        """Ningún par de segmentos no adyacentes de la línea central se cruza."""
        pista = pista_monaco()
        self.assertEqual(_cruces_propios(pista.centro), [])

    def test_muros_forma_y_hueco(self) -> None:
        """muros() (2n, 4), sin autointersección ni cruces, hueco mínimo > 0."""
        pista = pista_monaco()
        n = len(pista.centro)
        muros = pista.muros()
        self.assertEqual(muros.shape, (2 * n, 4))

        borde_izq = muros[:n, 0:2]
        borde_der = muros[n:, 0:2]
        self.assertEqual(_cruces_propios(borde_izq), [])
        self.assertEqual(_cruces_propios(borde_der), [])
        self.assertEqual(_cruces_entre(borde_izq, borde_der), [])

        hueco = np.hypot(borde_izq[:, 0] - borde_der[:, 0], borde_izq[:, 1] - borde_der[:, 1])
        # Con giros de ≤5° por vértice el hueco es ~2 * semiancho = 10 m.
        self.assertGreater(float(np.min(hueco)), 8.0)

    def test_separacion_entre_piernas(self) -> None:
        """Dos piernas del circuito separadas >30 m en arco distan >12 m."""
        pista = pista_monaco()
        longitud = pista.longitud_total
        ac = pista.acumulado[:-1]
        d_arco = np.abs(ac[:, None] - ac[None, :])
        d_arco = np.minimum(d_arco, longitud - d_arco)
        dist = np.hypot(
            pista.centro[:, 0][:, None] - pista.centro[:, 0][None, :],
            pista.centro[:, 1][:, None] - pista.centro[:, 1][None, :],
        )
        self.assertGreater(float(np.min(dist[d_arco > 30.0])), 12.0)

    def test_roundtrip_proyectar_punto_en(self) -> None:
        """proyectar(punto_en(s)) recupera s en 200 puntos de muestra."""
        pista = pista_monaco()
        longitud = pista.longitud_total
        s_mid = 0.5 * (pista.acumulado[:-1] + pista.acumulado[1:])
        idxs = np.linspace(0, len(pista.centro) - 1, 200).astype(int)
        for i in idxs:
            s = float(s_mid[i])
            x, y, _ = pista.punto_en(s)
            s2, lateral, _ = pista.proyectar(x, y)
            error = abs((s2 - s + longitud / 2) % longitud - longitud / 2)
            self.assertLess(error, 1e-6)
            self.assertLess(abs(lateral), 1e-6)

    def test_curvas_monaco(self) -> None:
        """14 secciones nombradas, en orden, con s crecientes; el túnel es el más largo."""
        pista = pista_monaco()
        nombres = [
            "Recta principal",
            "Sainte Dévote",
            "Casino (Massenet, izquierda)",
            "Casino (derecha)",
            "Mirabeau",
            "Loews (horquilla)",
            "Mirabeau Bas",
            "Portier",
            "Túnel",
            "Nouvelle Chicane",
            "Tabac",
            "Piscine",
            "Rascasse",
            "Anthony Noghes",
        ]
        hitos = pista.curvas_monaco
        self.assertEqual([nombre for nombre, _ in hitos], nombres)
        ss = [s for _, s in hitos]
        self.assertEqual(ss[0], 0.0)
        self.assertTrue(all(0.0 <= s < pista.longitud_total for s in ss))
        self.assertTrue(all(b > a for a, b in zip(ss, ss[1:])))

        por_nombre = dict(hitos)
        tunel = por_nombre["Nouvelle Chicane"] - por_nombre["Túnel"]
        self.assertAlmostEqual(tunel, 87.0, delta=0.05)
        self.assertGreater(tunel, 80.0)
        self.assertGreater(
            tunel,
            por_nombre["Sainte Dévote"] - por_nombre["Recta principal"],
        )

    def test_datos_monaco_json(self) -> None:
        """data/pista-monaco.json reproduce pista_monaco() con sus metadatos."""
        ruta = Path(__file__).resolve().parent.parent / "data" / "pista-monaco.json"
        self.assertTrue(ruta.is_file(), f"falta {ruta}")
        with ruta.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)

        pista = pista_monaco()
        self.assertEqual(datos["semiancho"], 5.0)
        self.assertTrue(np.allclose(np.array(datos["centro"]), pista.centro))
        self.assertEqual(len(datos["curvas"]), 14)
        self.assertEqual(
            [c["nombre"] for c in datos["curvas"]],
            [nombre for nombre, _ in pista.curvas_monaco],
        )
        for c, (_, s) in zip(datos["curvas"], pista.curvas_monaco):
            self.assertAlmostEqual(c["s"], s, delta=1e-6)

        cargada = Pista.cargar_json(ruta)
        self.assertAlmostEqual(cargada.longitud_total, pista.longitud_total, delta=1e-6)
        self.assertTrue(np.allclose(cargada.centro, pista.centro))


if __name__ == "__main__":
    unittest.main()
