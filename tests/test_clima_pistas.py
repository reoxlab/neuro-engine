"""Pruebas unitarias para los parámetros climáticos reales de las
24 pistas F1 (neuro_engine.clima_pistas).

Invariantes: las 24 claves presentes (incluida monaco);
lluvia_prob en [0, 1]; min <= max en cada rango; viento >= 0;
dirección en [0, 360); muestra_clima determinista por semilla y
con valores dentro de [min, max]; coherencia climática básica
(Mónaco y Baréin secos; Singapur y Spa lluviosos).
"""

import unittest

from neuro_engine.clima_pistas import CLAVES_PISTAS, CLIMA_PISTAS, muestra_clima

CLAVES_ESPERADAS = (
    "australia",
    "china",
    "japon",
    "barein",
    "arabia",
    "miami",
    "canada",
    "monaco",
    "espana",
    "austria",
    "gran-bretana",
    "belgica",
    "hungria",
    "paises-bajos",
    "italia",
    "madrid",
    "azerbaiyan",
    "singapur",
    "estados-unidos",
    "mexico",
    "brasil",
    "las-vegas",
    "catar",
    "abu-dabi",
)


class TestClimaPistas(unittest.TestCase):
    def test_24_claves_presentes(self):
        self.assertEqual(len(CLIMA_PISTAS), 24)
        self.assertEqual(set(CLIMA_PISTAS), set(CLAVES_ESPERADAS))
        self.assertEqual(tuple(CLAVES_PISTAS), CLAVES_ESPERADAS)
        self.assertIn("monaco", CLIMA_PISTAS)

    def test_campos_por_entrada(self):
        campos = {
            "ciudad",
            "mes",
            "lluvia_prob",
            "precip_min_mm_h",
            "precip_max_mm_h",
            "nieve_min_mm_h",
            "nieve_max_mm_h",
            "viento_min_m_s",
            "viento_max_m_s",
            "viento_direccion_grados",
            "fuente",
            "nota",
        }
        for clave, params in CLIMA_PISTAS.items():
            with self.subTest(clave=clave):
                self.assertEqual(set(params), campos, clave)
                self.assertTrue(params["fuente"], clave)
                self.assertTrue(params["nota"], clave)

    def test_lluvia_prob_en_rango(self):
        for clave, params in CLIMA_PISTAS.items():
            with self.subTest(clave=clave):
                prob = params["lluvia_prob"]
                self.assertIsInstance(prob, float, clave)
                self.assertGreaterEqual(prob, 0.0, clave)
                self.assertLessEqual(prob, 1.0, clave)

    def test_rangos_min_max_y_viento(self):
        for clave, params in CLIMA_PISTAS.items():
            with self.subTest(clave=clave):
                self.assertLessEqual(params["precip_min_mm_h"], params["precip_max_mm_h"], clave)
                self.assertLessEqual(params["nieve_min_mm_h"], params["nieve_max_mm_h"], clave)
                self.assertLessEqual(params["viento_min_m_s"], params["viento_max_m_s"], clave)
                self.assertGreaterEqual(params["precip_min_mm_h"], 0.0, clave)
                self.assertGreaterEqual(params["nieve_min_mm_h"], 0.0, clave)
                self.assertGreaterEqual(params["viento_min_m_s"], 0.0, clave)
                direccion = params["viento_direccion_grados"]
                self.assertGreaterEqual(direccion, 0, clave)
                self.assertLess(direccion, 360, clave)

    def test_muestra_determinista_por_semilla(self):
        for clave in CLAVES_ESPERADAS:
            with self.subTest(clave=clave):
                primera = muestra_clima(clave, 42)
                segunda = muestra_clima(clave, 42)
                self.assertEqual(primera, segunda, clave)
        self.assertNotEqual(muestra_clima("singapur", 1), muestra_clima("singapur", 2))

    def test_muestra_dentro_de_rangos(self):
        for clave in CLAVES_ESPERADAS:
            params = CLIMA_PISTAS[clave]
            for semilla in (0, 1, 7, 42, 123):
                with self.subTest(clave=clave, semilla=semilla):
                    m = muestra_clima(clave, semilla)
                    self.assertEqual(m["clave"], clave)
                    self.assertIsInstance(m["llueve"], bool)
                    if m["llueve"]:
                        self.assertGreaterEqual(m["precipitacion_mm_h"], params["precip_min_mm_h"])
                        self.assertLessEqual(m["precipitacion_mm_h"], params["precip_max_mm_h"])
                    else:
                        self.assertEqual(m["precipitacion_mm_h"], 0.0)
                    self.assertGreaterEqual(m["nieve_mm_h"], params["nieve_min_mm_h"])
                    self.assertLessEqual(m["nieve_mm_h"], params["nieve_max_mm_h"])
                    self.assertGreaterEqual(m["viento_m_s"], params["viento_min_m_s"])
                    self.assertLessEqual(m["viento_m_s"], params["viento_max_m_s"])
                    self.assertEqual(
                        m["viento_direccion_grados"],
                        params["viento_direccion_grados"],
                    )

    def test_muestra_sin_lluvia_precip_cero(self):
        # Baréin es casi siempre seco: en 100 semillas hay al menos
        # una seca, y en seco la precipitación es exactamente 0.0.
        secas = [
            semilla
            for semilla in range(100)
            if not muestra_clima("barein", semilla)["llueve"]
        ]
        self.assertTrue(secas)
        for semilla in secas[:5]:
            self.assertEqual(muestra_clima("barein", semilla)["precipitacion_mm_h"], 0.0)

    def test_coherencia_climatica_basica(self):
        # Desiertos del Golfo y Mediterráneo seco: lluvia rara.
        self.assertLess(CLIMA_PISTAS["monaco"]["lluvia_prob"], 0.25)
        self.assertLess(CLIMA_PISTAS["barein"]["lluvia_prob"], 0.10)
        self.assertLess(CLIMA_PISTAS["arabia"]["lluvia_prob"], 0.10)
        self.assertLess(CLIMA_PISTAS["catar"]["lluvia_prob"], 0.10)
        # Trópico húmedo y Ardenas: lluvia frecuente.
        self.assertGreater(CLIMA_PISTAS["singapur"]["lluvia_prob"], 0.50)
        self.assertGreater(CLIMA_PISTAS["belgica"]["lluvia_prob"], 0.35)
        self.assertGreater(CLIMA_PISTAS["brasil"]["lluvia_prob"], 0.40)
        # Singapur es la sede más lluviosa; Baréin/Arabia, las más secas.
        mas_lluviosa = max(CLIMA_PISTAS, key=lambda c: CLIMA_PISTAS[c]["lluvia_prob"])
        self.assertEqual(mas_lluviosa, "singapur")

    def test_nieve_cero_en_mes_de_carrera(self):
        # Ninguna de las 24 sedes nieva en su mes de carrera.
        for clave, params in CLIMA_PISTAS.items():
            with self.subTest(clave=clave):
                self.assertEqual(params["nieve_min_mm_h"], 0.0, clave)
                self.assertEqual(params["nieve_max_mm_h"], 0.0, clave)
        self.assertEqual(muestra_clima("canada", 42)["nieve_mm_h"], 0.0)

    def test_excepciones_de_rango_documentadas(self):
        # El docstring fija el rango base [0.25x, 3x] con dos
        # excepciones documentadas en la nota: tope desertico de
        # 5.0 mm/h (P mensual <= ~10 mm) y maximos tropicales de
        # 20-25 mm/h por los aguaceros convectivos.
        desiertos = ("barein", "arabia", "las-vegas", "catar", "abu-dabi")
        for clave in desiertos:
            with self.subTest(clave=clave):
                params = CLIMA_PISTAS[clave]
                self.assertEqual(params["precip_max_mm_h"], 5.0, clave)
                self.assertIn("recortado", params["nota"], clave)
        for clave in ("miami", "singapur", "brasil"):
            with self.subTest(clave=clave):
                self.assertGreaterEqual(
                    CLIMA_PISTAS[clave]["precip_max_mm_h"], 20.0, clave
                )

    def test_clave_desconocida(self):
        with self.assertRaises(KeyError):
            muestra_clima("imola", 42)


if __name__ == "__main__":
    unittest.main()
