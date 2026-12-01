"""Bordes de los árboles, contrato del muro y medición escalar en Mónaco."""

import unittest
from time import monotonic
from unittest.mock import patch

from neuro_engine.ambientes import coches
from neuro_engine.ambientes.coches import Coches
from neuro_engine.carrera import Carrera
from neuro_engine.hiperparametros import HiperparametrosPits
from neuro_engine.muro_v3 import (
    ARBOLES_V3, construir_arboles, costo_muro_v3, decidir_muro_v3,
    evaluar_arbol, validar_muro_v3,
)
from neuro_engine.pista import pista_monaco
from test_pits import accion_autopiloto


def correr_heat(muro):
    """Corre cuatro Coches independientes con el muro indicado y devuelve sus métricas.

    Se reutiliza el autopiloto de pits. Cada auto parte con semilla 42 y
    corre hasta diez vueltas en Mónaco, sin flota ni tráfico entre autos.
    El tiempo en pits incluye carril y box, en segundos de simulación.
    Se registra una decisión v3 por cada entrada efectiva al carril.
    """
    resultados = []
    aplicar_original = coches.aplicar_decision_muro

    def registrar_decision(coche, decision):
        """Anota gas en kg, desgaste y daño vivos, aplica decision y devuelve None."""
        decisiones.append((coche.combustible, coche.desgaste, coche.dano))
        aplicar_original(coche, decision)

    pista = pista_monaco()
    with patch.object(coches, "aplicar_decision_muro", registrar_decision):
        for _ in range(4):
            opciones = {"n_oculta": 4} if muro == "v3" else {}
            coche = Coches(
                pista=pista, max_pasos=60000, pits_activo=True, muro=muro, **opciones,
            )
            coche.reset(seed=42)
            decisiones = []
            entradas = []
            pasos_pits = 0
            combustible_cargado = 0.0
            limite = monotonic() + 120.0
            while coche.vueltas < 10 and not coche.terminado():
                if monotonic() >= limite:
                    raise TimeoutError(f"Muro {muro}: más de 120 s para un auto.")
                gas_antes = coche.combustible
                en_pits_antes = coche.en_pits
                decisiones_antes = len(decisiones)
                coche.paso(accion_autopiloto(coche))
                combustible_cargado += max(0.0, coche.combustible - gas_antes)
                pasos_pits += en_pits_antes or coche.en_pits
                if muro == "v3" and coche.en_pits and not en_pits_antes:
                    if len(decisiones) != decisiones_antes + 1:
                        raise AssertionError("Entrada v3 sin decisión registrada.")
                    entradas.append(decisiones[-1])
            resultados.append({
                "paradas": coche.paradas_pits,
                "tiempo_pits": pasos_pits * coche.DT,
                "combustible_cargado": combustible_cargado,
                "dano_final": coche.dano,
                "vueltas": coche.vueltas,
                "decisiones": decisiones,
                "entradas": entradas,
            })
    return resultados


def tabla_heat(resultados):
    """Devuelve la tabla Markdown para los resultados por versión de muro.

    Se totalizan paradas, tiempo, combustible y vueltas. El daño final
    se promedia por auto. Los disparadores pueden coincidir en una decisión.
    """
    filas = [
        "| Muro | Paradas | Tiempo en pits (s) | Carga (kg) | Daño final medio | Vueltas | Decisiones v3 | Gas bajo | Desgaste bajo | Daño alto |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for muro, autos in resultados.items():
        paradas = sum(auto["paradas"] for auto in autos)
        tiempo = sum(auto["tiempo_pits"] for auto in autos)
        carga = sum(auto["combustible_cargado"] for auto in autos)
        dano = sum(auto["dano_final"] for auto in autos) / len(autos)
        vueltas = sum(auto["vueltas"] for auto in autos)
        decisiones = [decision for auto in autos for decision in auto["decisiones"]]
        disparadores = "— | — | — | —"
        if muro == "v3":
            gas = sum(gas < 30.0 for gas, _, _ in decisiones)
            desgaste = sum(desgaste < 0.6 for _, desgaste, _ in decisiones)
            dano_alto = sum(dano >= 0.7 for _, _, dano in decisiones)
            disparadores = f"{len(decisiones)} | {gas} | {desgaste} | {dano_alto}"
        filas.append(
            f"| {muro} | {paradas} | {tiempo:.3f} | {carga:.3f} | {dano:.4f} | "
            f"{vueltas} | {disparadores} |"
        )
    return "\n".join(filas)


class TestMuroV3(unittest.TestCase):
    """Comprueba las cinco salidas, su costo y la integración escalar."""

    def setUp(self):
        """Prepara un estado sano de 13 entradas para cada prueba y devuelve None."""
        self.estado = Coches().estado_muro()
        self.estado["vueltas_restantes"] = 3

    def test_llamar(self):
        """Verifica los límites de cada disparador por separado y devuelve None."""
        for campo, valor, esperado in (
            ("dano", 0.7, True), ("dano", 0.6999, False),
            ("gas_kg", 30.0, False), ("gas_kg", 29.999, True),
            ("desgaste", 0.6, False), ("desgaste", 0.5999, True),
        ):
            with self.subTest(campo=campo, valor=valor):
                decision = decidir_muro_v3({**self.estado, campo: valor})
                self.assertIs(decision["llamar_pits"], esperado)

    def test_gas(self):
        """Comprueba los límites de vueltas y sus objetivos en kg y devuelve None."""
        for vueltas, objetivo in ((5, 120.0), (4, 105.0), (2, 55.0), (1, 28.0), (0, 28.0), (None, 120.0)):
            with self.subTest(vueltas=vueltas):
                estado = dict(self.estado, vueltas_restantes=vueltas, gas_kg=28.0)
                self.assertEqual(decidir_muro_v3(estado)["gas_objetivo_kg"], objetivo)

    def test_reparacion(self):
        """Comprueba el umbral inclusivo de reparación y devuelve None."""
        for dano, tiempo in ((0.3, 3.0), (0.2999, 0.0)):
            with self.subTest(dano=dano):
                estado = dict(self.estado, dano=dano)
                self.assertEqual(decidir_muro_v3(estado)["tiempo_reparacion_s"], tiempo)

    def test_ruedas(self):
        """Comprueba desgaste obligatorio y cambio temprano. Devuelve None."""
        for desgaste, vueltas, esperado in (
            (0.5999, 3, True), (0.6, 3, False), (0.7499, 3, False),
            (0.7499, 4, True), (0.75, 4, False), (0.7499, None, True),
        ):
            with self.subTest(desgaste=desgaste, vueltas=vueltas):
                estado = dict(self.estado, desgaste=desgaste, vueltas_restantes=vueltas)
                self.assertIs(decidir_muro_v3(estado)["cambio_ruedas"], esperado)

    def test_compuesto(self):
        """Comprueba lluvia positiva, seco y vueltas desconocidas. Devuelve None."""
        for lluvia, vueltas, esperado in (
            (0.0, 7, "blando"), (0.0, 8, "duro"), (0.0, None, "duro"),
            (0.001, 8, "medio"),
        ):
            with self.subTest(lluvia=lluvia, vueltas=vueltas):
                estado = dict(self.estado, lluvia_mm_h=lluvia, vueltas_restantes=vueltas)
                self.assertEqual(decidir_muro_v3(estado)["compuesto"], esperado)

    def test_aplicar_decision_sincroniza_compuesto_parada(self):
        """Comprueba que la decisión del muro fija el compuesto de la parada.

        aplicar_decision_muro con compuesto blando deja _compuesto_parada
        en blando y la parada lo monta al terminar las llantas, en vez
        de caer al plan por defecto (medio).
        """
        from neuro_engine.muro_v3 import aplicar_decision_muro

        coche = Coches()
        decision = {"llamar_pits": True, "gas_objetivo_kg": 80.0,
                    "tiempo_reparacion_s": 2.8, "cambio_ruedas": True,
                    "compuesto": "blando"}
        aplicar_decision_muro(coche, decision)
        self.assertEqual(coche._compuesto_parada, "blando")
        self.assertEqual(coche._muro_compuesto, "blando")
        coche.dano = 0.0
        coche.combustible = coche.F_max
        self.assertGreater(coche.iniciar_parada(), 0.0)
        while coche.en_parada:
            coche._paso_parada()
        self.assertEqual(coche.compuesto, "blando")
        self.assertEqual(coche.paradas_pits, 1)

    def test_entrar_pits_respeta_compuesto_del_muro(self):
        """entrar_pits conserva el compuesto fijado por el muro y lo monta.

        Sin la guarda de _compuesto_parada en entrar_pits, el blando del
        muro se reescribiría con decidir_muro (duro sin vueltas
        restantes) y la parada montaría duro en vez de blando.
        """
        from neuro_engine.muro_v3 import aplicar_decision_muro

        coche = Coches(pista=pista_monaco(), muro="v3", n_oculta=4)
        coche.reset(seed=1)
        coche.colocar_en(coche.pista.longitud_total - 40.0)
        decision = {"llamar_pits": True, "gas_objetivo_kg": 80.0,
                    "tiempo_reparacion_s": 2.8, "cambio_ruedas": True,
                    "compuesto": "blando"}
        aplicar_decision_muro(coche, decision)
        self.assertTrue(coche.entrar_pits())
        self.assertTrue(coche.en_pits)
        self.assertEqual(coche._compuesto_parada, "blando")
        coche.dano = 0.0
        coche.combustible = coche.F_max
        self.assertGreater(coche.iniciar_parada(), 0.0)
        while coche.en_parada:
            coche._paso_parada()
        self.assertEqual(coche.compuesto, "blando")
        self.assertEqual(coche.paradas_pits, 1)

    def test_entrar_pits_sin_decision_del_muro_decide_compuesto(self):
        """Sin decisión previa, entrar_pits fija el compuesto con decidir_muro.

        Cubre la otra rama de la guarda: con _compuesto_parada en None,
        entrar_pits decide el compuesto en vez de dejarlo sin fijar.
        """
        coche = Coches(pista=pista_monaco(), muro="v3", n_oculta=4)
        coche.reset(seed=1)
        coche.colocar_en(coche.pista.longitud_total - 40.0)
        self.assertIsNone(coche._compuesto_parada)
        esperado = coche.decidir_muro()["compuesto"]
        self.assertTrue(coche.entrar_pits())
        self.assertEqual(coche._compuesto_parada, esperado)

    def test_interfaz_y_determinismo(self):
        """Verifica tipos, orden y dependencia exclusiva del estado. Devuelve None."""
        primero = Coches()
        segundo = Coches(F_max=100.0)
        segundo.combustible = 12.0
        segundo.dano = 0.8
        referencia = primero.decidir_muro()
        estado = primero.estado_muro()
        for clave in ("vueltas_restantes", "posicion_carrera", "dif_primero"):
            self.assertIsNone(estado[clave])
        inicial = decidir_muro_v3(estado)
        self.assertEqual(list(inicial), list(referencia))
        self.assertEqual(
            [type(valor) for valor in inicial.values()],
            [type(valor) for valor in referencia.values()],
        )
        for coche in (primero, segundo):
            with patch.object(coche, "estado_muro", return_value=estado):
                self.assertEqual(decidir_muro_v3(coche.estado_muro()), inicial)

    def test_tope(self):
        """Verifica el costo de 25 nodos y los tres anchos. Devuelve None."""
        self.assertEqual(costo_muro_v3(), 25)
        self.assertIsNone(validar_muro_v3(4))
        for ancho in (5, 6):
            with self.subTest(ancho=ancho), self.assertRaises(ValueError):
                validar_muro_v3(ancho)

    def test_umbrales_configurables(self):
        """Comprueba que pits cambia umbrales y la recarga calculada. Devuelve None."""
        pits = HiperparametrosPits(
            pit_umbral_desgaste=0.5, pit_consumo_vuelta=20.0,
            pit_margen_combustible=4.0, d_umbral_parada=0.8,
        )
        estado = dict(self.estado, desgaste=0.55, gas_kg=25.0, dano=0.75)
        arboles = construir_arboles(pits)
        self.assertTrue(decidir_muro_v3(estado)["llamar_pits"])
        decision = decidir_muro_v3(estado, arboles)
        self.assertFalse(decision["llamar_pits"])
        self.assertFalse(decision["cambio_ruedas"])
        self.assertEqual(decision["gas_objetivo_kg"], 64.0)

    def test_version_invalida(self):
        """Comprueba que Coches rechaza versiones desconocidas. Devuelve None."""
        with self.assertRaises(ValueError):
            Coches(muro="v2")

    def test_capacidad_configurable(self):
        """Comprueba que el tanque lleno usa la capacidad en kg. Devuelve None."""
        estado = dict(self.estado, vueltas_restantes=5)
        arboles = construir_arboles(F_max=200.0)
        self.assertEqual(decidir_muro_v3(estado, arboles)["gas_objetivo_kg"], 200.0)
        coche = Coches(F_max=200.0, muro="v3", n_oculta=4)
        self.assertEqual(coche.decidir_muro()["gas_objetivo_kg"], 200.0)

    def test_capacidad_nula(self):
        """Comprueba que un tanque de 0 kg admite la decisión sin dividir. Devuelve None."""
        coche = Coches(F_max=0.0, muro="v3", n_oculta=4)
        decision = decidir_muro_v3(dict(self.estado, vueltas_restantes=5))
        coches.aplicar_decision_muro(coche, decision)
        self.assertEqual(coche.gas_objetivo_frac, 0.0)

    def test_umbrales_del_coche(self):
        """Comprueba que el método del coche lee sus cuatro umbrales. Devuelve None."""
        coche = Coches(
            muro="v3", n_oculta=4, pit_umbral_desgaste=0.5,
            pit_consumo_vuelta=20.0, pit_margen_combustible=4.0, d_umbral_parada=0.8,
        )
        coche.desgaste = 0.55
        coche.combustible = 25.0
        coche.dano = 0.75
        self.assertFalse(coche.decidir_muro()["llamar_pits"])
        estado = coche.estado_muro(vueltas_restantes=3)
        self.assertEqual(coche.decidir_muro(estado)["gas_objetivo_kg"], 64.0)

    def test_entrada_y_reset(self):
        """Verifica servicios al entrar al carril y su restauración. Devuelve None."""
        coche = Coches(
            muro="v3", n_oculta=4, gas_objetivo_frac=0.5, cambio_ruedas=False,
            reparar_en_parada=False, clima={"precipitacion_mm_h": 5.0},
        )
        longitud = coche.pista.longitud_total
        for distancia, en_pits, estrategia in (
            (100.0, False, (0.5, False, False, "medio")),
            (60.0, False, (0.5, False, False, "medio")),
            (40.0, True, (1.0, True, True, "medio")),
        ):
            with self.subTest(distancia=distancia):
                coche.combustible, coche.dano, coche.desgaste = 10.0, 0.8, 0.5
                coche.colocar_en(longitud - distancia)
                coche.paso(accion_autopiloto(coche))
                self.assertIs(coche.en_pits, en_pits)
                self.assertEqual(
                    (coche.gas_objetivo_frac, coche.cambio_ruedas,
                     coche.reparar_en_parada, coche._muro_compuesto), estrategia,
                )
        coche.reset()
        self.assertEqual(
            (coche.gas_objetivo_frac, coche.cambio_ruedas,
             coche.reparar_en_parada, coche._muro_compuesto),
            (0.5, False, False, "medio"),
        )
        coche.configurar_estrategia(None, {"gas_objetivo_frac": 0.75})
        coches.aplicar_decision_muro(coche, coche.decidir_muro())
        coche.reset()
        self.assertEqual(coche.gas_objetivo_frac, 0.75)

    def test_carrera(self):
        """Ejecuta la carrera escalar de tres salidas con h=4. Devuelve None."""
        pista = pista_monaco()
        carrera = Carrera(pista, [[0.0] * 71], muro="v3", n_oculta=4)
        coche = carrera.coches[0]
        self.assertEqual(coche.muro, "v3")
        for _ in range(3):
            carrera.paso()
        self.assertEqual(coche.pasos, 3)
        with self.assertRaises(ValueError):
            Carrera(pista, [[0.0] * 71], muro="v3")
        for ancho in (5, 6):
            with self.subTest(ancho=ancho), self.assertRaises(ValueError):
                coche.configurar_estrategia(ancho, None)
        self.assertEqual(coche.capas[1], 4)

    def test_arboles_inmutables(self):
        """Comprueba la protección de los árboles por defecto. Devuelve None."""
        with self.assertRaises(TypeError):
            ARBOLES_V3["gas"] = {}
        with self.assertRaises(TypeError):
            ARBOLES_V3["gas"]["no"]["t"] = 3
        self.assertEqual(decidir_muro_v3(self.estado)["gas_objetivo_kg"], 80.0)

    def test_operador_invalido(self):
        """Comprueba que un operador desconocido lanza ValueError. Devuelve None."""
        arbol = {"f": "dano", "t": 0.0, "op": "<", "si": True, "no": False}
        with self.assertRaises(ValueError):
            evaluar_arbol(arbol, self.estado)

    def test_heat(self):
        """Compara cuatro autos escalares por muro y verifica la tabla 3. Devuelve None."""
        with patch.object(coches, "aplicar_decision_muro") as aplicar:
            resultados = {"v1": correr_heat("v1")}
            aplicar.assert_not_called()
        resultados["v3"] = correr_heat("v3")
        print(tabla_heat(resultados))
        for muro, tiempo, carga in (("v1", 137.0, 780.881), ("v3", 137.4, 679.924)):
            with self.subTest(muro=muro):
                autos = resultados[muro]
                for auto in autos:
                    self.assertEqual(auto["vueltas"], 10)
                    self.assertGreater(auto["paradas"], 0)
                self.assertEqual(sum(auto["vueltas"] for auto in autos), 40)
                self.assertEqual(sum(auto["paradas"] for auto in autos), 8)
                self.assertAlmostEqual(sum(auto["tiempo_pits"] for auto in autos), tiempo, places=3)
                self.assertAlmostEqual(
                    sum(auto["combustible_cargado"] for auto in autos), carga, places=3,
                )
        for auto in resultados["v3"]:
            self.assertEqual(len(auto["entradas"]), auto["paradas"])
            self.assertEqual(auto["decisiones"], auto["entradas"])
            for gas, desgaste, dano in auto["decisiones"]:
                self.assertTrue(gas < 30.0 or desgaste < 0.6 or dano >= 0.7)
                self.assertFalse(gas > 115.0 and desgaste > 0.95 and dano < 0.05)
