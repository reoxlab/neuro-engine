"""Pruebas unitarias para las pistas F1 del grupo C (neuro_engine.pistas_f1_c)."""

import math
import unittest

import numpy as np

from neuro_engine.pistas_f1_c import ESCALA_F1, REGISTRO_PISTAS, VUELTAS_CORTO


def _cruces_propios(polilinea: np.ndarray) -> list[tuple[int, int]]:
    """Pares de segmentos no adyacentes que se cruzan propiamente (copia de test_pista.py)."""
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


def _radio_minimo(polilinea: np.ndarray) -> float:
    """Radio mínimo de giro estimado por el circuncírculo de cada tripleta de vértices.

    Tres puntos consecutivos sobre un arco circular tienen por circunradio exactamente
    el radio del arco; en rectas la tripleta es colineal y se omite. El mínimo sobre
    todas las tripletas es, por tanto, el radio mínimo de giro del trazado.
    """
    n = len(polilinea)
    radios: list[float] = []
    for i in range(n):
        p0 = polilinea[i - 1]
        p1 = polilinea[i]
        p2 = polilinea[(i + 1) % n]
        a = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
        b = float(np.hypot(p0[0] - p2[0], p0[1] - p2[1]))
        c = float(np.hypot(p0[0] - p1[0], p0[1] - p1[1]))
        area2 = abs(float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])))
        if area2 < 1e-9:
            continue
        radios.append(a * b * c / (2.0 * area2))
    return float(min(radios))


CLAVES = ["singapur", "estados-unidos", "mexico", "brasil", "las-vegas", "catar", "abu-dabi"]

ATTR_CURVAS = {
    "singapur": "curvas_singapur",
    "estados-unidos": "curvas_estados_unidos",
    "mexico": "curvas_mexico",
    "brasil": "curvas_brasil",
    "las-vegas": "curvas_las_vegas",
    "catar": "curvas_catar",
    "abu-dabi": "curvas_abu_dabi",
}


class TestRegistroPistasF1C(unittest.TestCase):
    """Verifica el registro, las vueltas y la geometría de las 7 pistas del grupo C."""

    def test_registro_completo(self) -> None:
        """Claves exactas, campos exactos y constructores llamables."""
        self.assertEqual(set(REGISTRO_PISTAS), set(CLAVES))
        for clave, entrada in REGISTRO_PISTAS.items():
            self.assertEqual(
                set(entrada),
                {"nombre", "pais", "longitud_real_m", "curvas", "vueltas", "constructor"},
                msg=clave,
            )
            self.assertTrue(callable(entrada["constructor"]), msg=clave)
            self.assertEqual(entrada["constructor"]().semiancho, 5.0, msg=clave)

    def test_vueltas_formato_real(self) -> None:
        """vueltas × longitud_real_m está entre 300 y 315 km (formato ~305 km)."""
        self.assertEqual(VUELTAS_CORTO, 10)
        for clave, entrada in REGISTRO_PISTAS.items():
            distancia = entrada["vueltas"] * entrada["longitud_real_m"]
            self.assertGreaterEqual(distancia, 300_000, msg=clave)
            self.assertLessEqual(distancia, 315_000, msg=clave)

    def test_geometria_por_pista(self) -> None:
        """Por pista: cierre, longitud ±5 %, radio mínimo, sin autointersecciones,

        muros sin colapsar, vértices y curvas_<clave> con el nº declarado."""
        for clave in CLAVES:
            with self.subTest(pista=clave):
                entrada = REGISTRO_PISTAS[clave]
                pista = entrada["constructor"]()

                # Lazo cerrado (< 1e-6 m entre s=0 y s=L).
                x0, y0, _ = pista.punto_en(0.0)
                xL, yL, _ = pista.punto_en(pista.longitud_total)
                self.assertLess(math.hypot(xL - x0, yL - y0), 1e-6)

                # Longitud total dentro de ±5 % de longitud_real × 0.17816.
                objetivo = entrada["longitud_real_m"] * ESCALA_F1
                self.assertLessEqual(
                    abs(pista.longitud_total - objetivo) / objetivo, 0.05
                )

                # Radio mínimo de giro >= 10 m y muros sin colapsar.
                rmin = _radio_minimo(pista.centro)
                self.assertGreaterEqual(rmin, 10.0)
                self.assertLess(pista.semiancho, rmin)
                n = len(pista.centro)
                muros = pista.muros()
                self.assertEqual(muros.shape, (2 * n, 4))
                borde_izq = muros[:n, 0:2]
                borde_der = muros[n:, 0:2]
                hueco = np.hypot(
                    borde_izq[:, 0] - borde_der[:, 0], borde_izq[:, 1] - borde_der[:, 1]
                )
                self.assertGreater(float(np.min(hueco)), 8.0)

                # Sin autointersecciones de la línea central.
                self.assertEqual(_cruces_propios(pista.centro), [])

                # Nº de vértices >= 8.
                self.assertGreaterEqual(n, 8)

                # curvas_<clave> con el nº de curvas declarado, s crecientes en [0, L).
                hitos = getattr(pista, ATTR_CURVAS[clave])
                self.assertEqual(len(hitos), entrada["curvas"])
                ss = [s for _, s in hitos]
                self.assertTrue(all(0.0 <= s < pista.longitud_total for s in ss))
                self.assertTrue(all(b > a for a, b in zip(ss, ss[1:])))

    def test_determinismo_y_semiancho(self) -> None:
        """Dos llamadas dan la misma polilínea y curvas; el semiancho no mueve el centro."""
        for clave in CLAVES:
            with self.subTest(pista=clave):
                constructor = REGISTRO_PISTAS[clave]["constructor"]
                a = constructor()
                b = constructor()
                self.assertTrue(np.array_equal(a.centro, b.centro))
                self.assertEqual(a.longitud_total, b.longitud_total)
                self.assertEqual(
                    getattr(a, ATTR_CURVAS[clave]), getattr(b, ATTR_CURVAS[clave])
                )
                estrecha = constructor(semiancho=4.0)
                self.assertTrue(np.array_equal(estrecha.centro, a.centro))
                self.assertEqual(estrecha.semiancho, 4.0)


if __name__ == "__main__":
    unittest.main()

