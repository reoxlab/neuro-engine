"""Pruebas del registro único de las 24 pistas de F1
(neuro_engine.registro_pistas): fusión de los 3 lotes + Mónaco,
cargador pista_por_nombre (clave/nombre/alias), formatos corto/real,
LISTA_PISTAS con clima, y conexión de --pista en entrenar.py.
"""

import unittest

from neuro_engine.entrenar import resolver_pista
from neuro_engine.registro_pistas import (
    CLIMA_DISPONIBLE,
    ESCALA,
    LISTA_PISTAS,
    ORDEN_CALENDARIO,
    REGISTRO_PISTAS,
    VUELTAS_CORTO,
    clima_para,
    normalizar_clave,
    pista_por_nombre,
    vueltas_para,
)

ORDEN_ESPERADO = (
    "australia",
    "china",
    "japon",
    "barein",
    "arabia",
    "miami",
    "monaco",
    "canada",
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

CAMPOS_CLIMA = {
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


class TestRegistroFusionado(unittest.TestCase):
    def test_24_claves_en_orden_de_calendario(self):
        self.assertEqual(ORDEN_CALENDARIO, ORDEN_ESPERADO)
        self.assertEqual(list(REGISTRO_PISTAS), list(ORDEN_ESPERADO))
        self.assertEqual(len(REGISTRO_PISTAS), 24)

    def test_campos_del_registro(self):
        for clave, reg in REGISTRO_PISTAS.items():
            with self.subTest(clave=clave):
                self.assertEqual(
                    set(reg),
                    {"nombre", "pais", "longitud_real_m", "curvas",
                     "vueltas", "constructor"},
                )
                self.assertIsInstance(reg["longitud_real_m"], int)
                self.assertIsInstance(reg["curvas"], int)
                self.assertIsInstance(reg["vueltas"], int)

    def test_distancia_de_carrera_300_315_km_salvo_monaco(self):
        for clave, reg in REGISTRO_PISTAS.items():
            distancia_km = reg["vueltas"] * reg["longitud_real_m"] / 1000.0
            with self.subTest(clave=clave):
                if clave == "monaco":
                    # Excepción histórica: 78 x 3337 m = 260,3 km.
                    self.assertAlmostEqual(distancia_km, 260.3, delta=0.5)
                else:
                    self.assertGreaterEqual(distancia_km, 300.0)
                    self.assertLessEqual(distancia_km, 315.0)
        # Madrid es la distancia mayor del calendario: 57 x 5474 = 312,0 km.
        madrid = REGISTRO_PISTAS["madrid"]
        self.assertAlmostEqual(
            madrid["vueltas"] * madrid["longitud_real_m"] / 1000.0, 312.0, delta=0.1
        )

    def test_lista_pistas_metadatos_y_clima(self):
        self.assertEqual(len(LISTA_PISTAS), 24)
        self.assertEqual(
            [e["clave"] for e in LISTA_PISTAS], list(ORDEN_ESPERADO)
        )
        for entrada in LISTA_PISTAS:
            with self.subTest(clave=entrada["clave"]):
                self.assertEqual(
                    set(entrada),
                    {"clave", "nombre", "pais", "longitud_real_m",
                     "longitud_sim_m", "curvas", "vueltas",
                     "vueltas_corto", "clima"},
                )
                self.assertAlmostEqual(
                    entrada["longitud_sim_m"],
                    entrada["longitud_real_m"] * ESCALA,
                    delta=1e-6,
                )
                self.assertEqual(entrada["vueltas_corto"], VUELTAS_CORTO)
                self.assertEqual(entrada["vueltas"],
                                 REGISTRO_PISTAS[entrada["clave"]]["vueltas"])
                if CLIMA_DISPONIBLE:
                    self.assertIsInstance(entrada["clima"], dict)
                    self.assertEqual(set(entrada["clima"]), CAMPOS_CLIMA)
                else:
                    self.assertIsNone(entrada["clima"])


class TestPistaPorNombre(unittest.TestCase):
    def test_defecto_es_monaco(self):
        for valor in (None, "", "defecto", "monaco", "Mónaco", "MONACO"):
            with self.subTest(valor=valor):
                pista = pista_por_nombre(valor)
                self.assertEqual(pista.clave_pista, "monaco")
                self.assertAlmostEqual(pista.longitud_total, 594.51, delta=0.5)
                self.assertEqual(pista.vueltas_carrera, 78)
                self.assertEqual(pista.formato_carrera, "real")

    def test_alias(self):
        casos = {
            "Suzuka": "japon",
            "Silverstone": "gran-bretana",
            "Spa": "belgica",
            "spa-francorchamps": "belgica",
            "Madring": "madrid",
            "COTA": "estados-unidos",
            "Interlagos": "brasil",
            "Yeda": "arabia",
            "Zandvoort": "paises-bajos",
            "Baku": "azerbaiyan",
            "Lusail": "catar",
            "Yas Marina": "abu-dabi",
            "Montreal": "canada",
            "Barcelona": "espana",
            "Monza": "italia",
            "Shanghai": "china",
        }
        for alias, clave in casos.items():
            with self.subTest(alias=alias):
                self.assertEqual(normalizar_clave(alias), clave)
                self.assertEqual(pista_por_nombre(alias).clave_pista, clave)

    def test_formatos_corto_y_real(self):
        self.assertEqual(VUELTAS_CORTO, 10)
        pista = pista_por_nombre("spa", formato="corto")
        self.assertEqual(pista.vueltas_carrera, 10)
        self.assertEqual(pista.formato_carrera, "corto")
        self.assertEqual(vueltas_para("spa", "corto"), 10)
        self.assertEqual(vueltas_para("spa", "real"), 44)
        self.assertEqual(pista_por_nombre("spa").vueltas_carrera, 44)

    def test_desconocida_y_formato_malo(self):
        # "españa" NO es desconocida: normaliza a la clave "espana".
        for mala in ("imola", "lemans", "portimao"):
            with self.subTest(mala=mala):
                with self.assertRaises(ValueError):
                    pista_por_nombre(mala)
        with self.assertRaises(ValueError):
            pista_por_nombre("spa", formato="largo")
        with self.assertRaises(ValueError):
            normalizar_clave("")

    def test_todas_construyen_y_curvas_declaradas(self):
        for clave in ORDEN_CALENDARIO:
            with self.subTest(clave=clave):
                pista = pista_por_nombre(clave)
                attr = getattr(pista, f"curvas_{clave.replace('-', '_')}")
                self.assertEqual(len(attr), REGISTRO_PISTAS[clave]["curvas"])
                nominal = REGISTRO_PISTAS[clave]["longitud_real_m"] * ESCALA
                self.assertAlmostEqual(pista.longitud_total, nominal,
                                       delta=0.005 * nominal)

    def test_clima_en_la_pista(self):
        pista = pista_por_nombre("monaco")
        if CLIMA_DISPONIBLE:
            self.assertIsInstance(pista.clima, dict)
            self.assertEqual(set(pista.clima), CAMPOS_CLIMA)
            self.assertEqual(pista.clima["ciudad"], "Mónaco")
        else:
            self.assertIsNone(pista.clima)
        self.assertIsInstance(clima_para("spa"), (dict, type(None)))


class TestResolverPistaEntrenar(unittest.TestCase):
    def test_pista_f1_por_nombre(self):
        pista = resolver_pista("spa")
        self.assertIsNotNone(pista)
        self.assertEqual(pista.clave_pista, "belgica")
        self.assertAlmostEqual(pista.longitud_total, 1247.83, delta=1.0)

    def test_defecto_y_monaco_sin_cambio(self):
        self.assertIsNone(resolver_pista(None))
        self.assertIsNone(resolver_pista("defecto"))
        pista = resolver_pista("monaco")
        self.assertEqual(pista.clave_pista, "monaco")

    def test_ruta_inexistente_sigue_dando_value_error(self):
        with self.assertRaises(ValueError):
            resolver_pista("no-existe.json")


@unittest.skipUnless(CLIMA_DISPONIBLE, "módulo clima_pistas no presente")
class TestMuestraClima(unittest.TestCase):
    def test_muestra_determinista(self):
        from neuro_engine.clima_pistas import CLIMA_PISTAS, muestra_clima

        self.assertEqual(set(CLIMA_PISTAS), set(ORDEN_ESPERADO))
        a = muestra_clima("monaco", 42)
        b = muestra_clima("monaco", 42)
        self.assertEqual(a, b)
        self.assertEqual(
            set(a),
            {"clave", "llueve", "precipitacion_mm_h", "nieve_mm_h",
             "viento_m_s", "viento_direccion_grados"},
        )
        # Otra semilla cambia el muestreo (al menos el viento).
        c = muestra_clima("belgica", 43)
        self.assertNotEqual(
            muestra_clima("belgica", 42)["viento_m_s"], c["viento_m_s"]
        )


if __name__ == "__main__":
    unittest.main()
