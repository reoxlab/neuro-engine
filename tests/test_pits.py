"""Pruebas del sistema de pits: carril, límite de velocidad, parada, reglas,
daño por choques e interfaz del muro v1.

Cubre el carril de pits auto-generado como paralelo de la recta de meta
(ventana de arco s en [L-50, 50], box en s=0), el límite de 60 km/h
enforced en el carril, la parada con recarga por caudal + cambio de
llantas (W -> 1.0) + reparación proporcional al daño, las reglas de
parada por umbrales (sin IA estratega), el daño por choques (proporcional
a m·|Δv|, con degradación, parada obligada y retiro) y la interfaz fija
del muro v1 (13 entradas, 5 salidas), y la afinación de combustible
(stint ~5 vueltas; carrera de 10 vueltas en Mónaco viable con 1-2 paradas).

El autopiloto determinista de este archivo (persecución pura + velocidad
limitada por curvatura) solo sirve para medir consumo/desgaste y para la
carrera simulada; no es parte del motor.
"""

import math
import unittest

import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.pista import pista_monaco, pista_por_defecto


def accion_autopiloto(env: Coches) -> tuple[float, float]:
    """Persecución pura a la línea central + velocidad limitada por curvatura.

    Mira un punto 10 m por delante sobre la línea central y limita la
    velocidad por la curvatura MÁXIMA muestreada cada 5 m hasta 40 m por
    delante (v = 0.75 * sqrt(a_lat_max * mu_ef / kappa)). El muestreo por
    máximo (no una sola ventana 5-25 m, que promedia y subestima las
    curvas cerradas de Mónaco) es lo que evita que el autopiloto se salga
    en Casino/Massenet. En pits no se usa: el propio ambiente toma el
    control del auto.
    """
    L = env.pista.longitud_total
    s = env._s_ultimo
    x_obj, y_obj, _ = env.pista.punto_en((s + 10.0) % L)
    deseado = math.atan2(y_obj - env.y, x_obj - env.x)
    err = (deseado - env.rumbo + math.pi) % (2.0 * math.pi) - math.pi
    steer = max(-1.0, min(1.0, 2.5 * err))
    kappa_max = 0.0
    for d in range(5, 41, 5):
        _, _, a1 = env.pista.punto_en((s + float(d)) % L)
        _, _, a2 = env.pista.punto_en((s + float(d) + 5.0) % L)
        giro = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
        kappa_max = max(kappa_max, abs(giro) / 5.0)
    if kappa_max > 1e-4:
        v_curva = 0.75 * math.sqrt(
            env.a_lat_max * env.mu_efectivo() / kappa_max
        )
    else:
        v_curva = env.v_max
    return steer, min(env.v_max, v_curva)


def correr_vueltas(
    env: Coches, n_vueltas: int, max_pasos: int = 60000
) -> dict[str, float]:
    """Corre con autopiloto hasta completar n_vueltas (o agotar pasos).

    Devuelve vueltas, paradas, pasos, combustible mínimo visto y
    desgaste mínimo visto.
    """
    f_min = env.combustible
    w_min = env.desgaste
    while env.vueltas < n_vueltas and env.pasos < max_pasos:
        if env.terminado():
            break
        env.paso(accion_autopiloto(env))
        f_min = min(f_min, env.combustible)
        w_min = min(w_min, env.desgaste)
    return {
        "vueltas": float(env.vueltas),
        "paradas": float(env.paradas_pits),
        "pasos": float(env.pasos),
        "F_min": float(f_min),
        "W_min": float(w_min),
        "chocado": bool(env.chocado),
        "estancado": bool(env.estancado),
    }


class TestCarrilPits(unittest.TestCase):
    """Geometría del carril: ventana, desplazamiento lateral y box."""

    def test_ventana_y_offset_del_carril(self) -> None:
        """Entrada en L-50, salida en 50, box en s=0, offset = semiancho+1+3."""
        env = Coches(pista=pista_monaco())
        L = env.pista.longitud_total
        self.assertAlmostEqual(env.pit_entrada_s, L - 50.0)
        self.assertAlmostEqual(env.pit_salida_s, 50.0)
        self.assertAlmostEqual(env.pit_box_s, 0.0)
        self.assertAlmostEqual(env.pit_longitud_total, 100.0)
        self.assertAlmostEqual(env.pit_offset, 5.0 + 1.0 + 3.0)  # 9.0 m
        # El punto del carril está a pit_offset de la línea central.
        for s in (L - 25.0, 0.0, 25.0):
            xp, yp, _ = env.punto_en_pits(s)
            xc, yc, _ = env.pista.punto_en(s)
            self.assertAlmostEqual(math.hypot(xp - xc, yp - yc), 9.0, places=9)

    def test_carril_generaliza_a_otra_pista(self) -> None:
        """En la pista por defecto el offset usa su semiancho (6+1+3=10)."""
        env = Coches(pista=pista_por_defecto())
        self.assertAlmostEqual(env.pit_offset, 10.0)
        self.assertAlmostEqual(
            env.pit_entrada_s, env.pista.longitud_total - 50.0
        )

    def test_entrar_pits_solo_en_ventana(self) -> None:
        """entrar_pits() falla a mitad de pista y funciona cerca de la meta."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(200.0)
        self.assertFalse(env.entrar_pits())
        self.assertFalse(env.en_pits)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.entrar_pits())
        self.assertTrue(env.en_pits)

    def test_transito_completo_entrada_box_salida(self) -> None:
        """El auto entra, se detiene en el box, sale y sigue sin chocar."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.entrar_pits())
        # Conducir con acción tonta: en pits manda el ambiente, no la red.
        while not env.en_parada and env.pasos < 5000 and not env.terminado():
            env.paso((0.0, env.v_max))
        self.assertTrue(env.en_parada, "el auto debe detenerse en el box")
        # Termina la parada y sale del carril.
        while env.en_pits and env.pasos < 20000 and not env.terminado():
            env.paso((0.0, env.v_max))
        self.assertFalse(env.en_pits)
        self.assertEqual(env.paradas_pits, 1)
        self.assertFalse(env.chocado)
        self.assertFalse(env.estancado)

    def test_entrar_a_mitad_de_ventana_inicia_recorrido(self) -> None:
        """Entrar a 40 m de la meta (10 m dentro del carril) inicia recorrido en 10."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.entrar_pits())
        self.assertAlmostEqual(env._pits_recorrido, 10.0)


class TestLimiteVelocidadPits(unittest.TestCase):
    """El límite de 60 km/h (16.7 m/s) se enforce dentro del carril."""

    def test_velocidad_no_supera_limite_en_pits(self) -> None:
        """Entrando a 25 m/s, tras 2 s en el carril v <= 16.7 + 0.5."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        env.v = 25.0
        self.assertTrue(env.entrar_pits())
        v_max_visto = 0.0
        for _ in range(300):  # 5 s: frenada + tramo antes del box
            if env.en_parada:
                break
            env.paso((0.0, env.v_max))
            if env.pasos > 120:  # pasados 2 s de frenada
                v_max_visto = max(v_max_visto, env.v)
        self.assertLessEqual(v_max_visto, env.pit_v_max + 0.5)

    def test_fuera_de_pits_no_hay_tope(self) -> None:
        """En pista el auto puede superar 16.7 m/s (v_max = 25)."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.v = 20.0
        for _ in range(60):
            env.paso((0.0, env.v_max))
        self.assertGreater(env.v, env.pit_v_max)


class TestParadaPits(unittest.TestCase):
    """Tiempo de parada: recarga y cambio de llantas en paralelo."""

    def _env_en_box(self, F: float, W: float) -> Coches:
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.combustible = F
        env.desgaste = W
        x, y, rumbo = env.punto_en_pits(0.0)
        env.x, env.y, env.posicion, env.rumbo = x, y, (x, y), rumbo
        env._s_ultimo = 0.0
        return env

    def test_tiempo_parada_es_maximo_de_recarga_y_llantas(self) -> None:
        """Cargar 100 kg toma 2.5 s y las llantas se cambian en 2 s."""
        env = self._env_en_box(F=20.0, W=0.5)
        estimado = env.tiempo_parada_estimado()
        self.assertAlmostEqual(estimado, max(100.0 / 40.0, 2.0), places=9)
        env.iniciar_parada()
        pasos_ini = env.pasos
        x0, y0 = env.x, env.y
        while env.en_parada and env.pasos - pasos_ini < 5000:
            env.paso((0.0, env.v_max))
            self.assertAlmostEqual(env.x, x0, places=9)
            self.assertAlmostEqual(env.y, y0, places=9)
            self.assertAlmostEqual(env.v, 0.0, places=9)
        self.assertFalse(env.en_parada)
        self.assertEqual(env.paradas_pits, 1)
        t_real = (env.pasos - pasos_ini) * env.DT
        self.assertEqual(t_real, estimado)
        self.assertAlmostEqual(env.combustible, env.F_max, places=9)
        self.assertAlmostEqual(env.desgaste, 1.0, places=9)

    def test_recarga_progresiva_por_caudal(self) -> None:
        """Durante el servicio se cargan 40 kg en el primer segundo."""
        env = self._env_en_box(F=20.0, W=1.0)
        env.iniciar_parada()
        for _ in range(60):  # 1 s de repostaje
            env.paso((0.0, env.v_max))
        self.assertAlmostEqual(env.combustible, 60.0, places=9)
        self.assertEqual(env._parada_fase, "servicio")

    def test_sin_repostaje_solo_llantas(self) -> None:
        """Con el tanque lleno la parada dura solo los 2 s de llantas."""
        env = self._env_en_box(F=120.0, W=0.4)
        self.assertAlmostEqual(env.tiempo_parada_estimado(), 2.0)
        env.iniciar_parada()
        pasos_ini = env.pasos
        while env.en_parada and env.pasos - pasos_ini < 5000:
            env.paso((0.0, env.v_max))
        t_real = (env.pasos - pasos_ini) * env.DT
        self.assertEqual(t_real, 2.0)
        self.assertAlmostEqual(env.desgaste, 1.0, places=9)

    def test_parada_no_dispara_estancamiento(self) -> None:
        """El contador de estancamiento se reinicia durante el servicio."""
        env = self._env_en_box(F=20.0, W=0.5)
        env.stall_pasos = 60
        env.iniciar_parada()
        for _ in range(2000):
            if not env.en_parada:
                break
            env.paso((0.0, env.v_max))
        self.assertFalse(env.estancado)
        self.assertFalse(env.terminado())


class TestReglasParada(unittest.TestCase):
    """Decisión de parar por umbrales (reglas, no IA)."""

    def test_no_para_con_F_y_W_sanos(self) -> None:
        """Tanque lleno y W=1.0: no decide parar ni junto a la entrada."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertFalse(env.debe_parar())
        self.assertFalse(env.decidir_pits())

    def test_para_con_combustible_bajo(self) -> None:
        """F=10 kg (< 25+5) cerca de la entrada: decide parar."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.combustible = 10.0
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.debe_parar())
        self.assertTrue(env.decidir_pits())

    def test_para_con_desgaste_bajo(self) -> None:
        """W=0.5 (< 0.6) con tanque lleno cerca de la entrada: decide parar."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.desgaste = 0.5
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.debe_parar())
        self.assertTrue(env.decidir_pits())

    def test_no_decide_lejos_de_la_entrada(self) -> None:
        """Con F bajo a mitad de pista no decide (espera a la entrada)."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.combustible = 10.0
        env.colocar_en(200.0)
        self.assertTrue(env.debe_parar())
        self.assertFalse(env.decidir_pits())

    def test_umbral_combustible_es_una_vuelta_mas_margen(self) -> None:
        """F=29 kg para; F=31 kg no para (umbral 25+5=30)."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        env.combustible = 29.0
        self.assertTrue(env.decidir_pits())
        env.combustible = 31.0
        self.assertFalse(env.decidir_pits())

    def test_decision_automatica_en_paso(self) -> None:
        """paso() entra solo a pits si decide parar al acercarse.

        A 40 m de la meta el auto ya está dentro de la ventana del carril
        (que empieza 50 m antes); a 60 m aún no, y entrar_pits() falla.
        """
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.combustible = 10.0
        env.colocar_en(env.pista.longitud_total - 40.0)
        env.paso((0.0, env.v_max))
        self.assertTrue(env.en_pits)


class TestAfinacionCombustible(unittest.TestCase):
    """Stint ~5 vueltas; carrera de 10 vueltas viable con 1-2 paradas."""

    def test_stint_aproxima_5_vueltas(self) -> None:
        """2 vueltas con autopiloto: F_MAX / (kg/vuelta) entre 4.5 y 5.5."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        F_ini = env.combustible
        while env.vueltas < 2 and env.pasos < 20000:
            if env.terminado():
                break
            env.paso(accion_autopiloto(env))
        self.assertEqual(env.vueltas, 2)
        self.assertFalse(env.chocado)
        gasto_vuelta = (F_ini - env.combustible) / 2.0
        stint = env.F_max / gasto_vuelta
        self.assertGreaterEqual(stint, 4.5)
        self.assertLessEqual(stint, 5.5)

    def test_carrera_10_vueltas_con_1_o_2_paradas(self) -> None:
        """Mónaco, 10 vueltas, autopiloto + decisiones automáticas."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        res = correr_vueltas(env, 10)
        self.assertEqual(res["vueltas"], 10.0)
        self.assertFalse(res["chocado"])
        self.assertFalse(res["estancado"])
        self.assertGreater(res["F_min"], 0.0, "el auto no debe quedarse seco")
        self.assertGreaterEqual(res["paradas"], 1.0)
        self.assertLessEqual(res["paradas"], 2.0)


class TestTelemetriaPits(unittest.TestCase):
    """La telemetría expone el estado de pits."""

    def test_telemetria_incluye_pits(self) -> None:
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        tel = env.telemetria()
        for clave in ("en_pits", "en_parada", "paradas_pits", "tiempo_paradas"):
            self.assertIn(clave, tel)
        self.assertFalse(tel["en_pits"])
        self.assertEqual(tel["paradas_pits"], 0)


class TestDanoPorChoques(unittest.TestCase):
    """Daño proporcional a m·|Δv|, degradación, parada obligada y retiro."""

    def test_dano_proporcional_al_momento(self) -> None:
        """ΔD = 0.5·(m·|Δv|)/(700·25): roce ~0.05, choque fuerte ~0.59."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        d_roce = env.registrar_dano(2.0)
        self.assertAlmostEqual(d_roce, 0.5 * 820.0 * 2.0 / 17500.0, places=6)
        self.assertAlmostEqual(env.dano, d_roce, places=9)
        # Fuga de combustible proporcional al daño y al combustible presente.
        self.assertAlmostEqual(
            env.combustible, 120.0 - 0.1 * d_roce * 120.0, places=9
        )
        env2 = Coches(pista=pista_monaco())
        env2.reset(seed=1)
        d_fuerte = env2.registrar_dano(25.0)
        self.assertAlmostEqual(d_fuerte, 0.5 * 820.0 * 25.0 / 17500.0, places=6)
        self.assertGreater(d_fuerte, 0.5)

    def test_choque_entre_autos_suma_dano(self) -> None:
        """Choque entre autos: v se parte por la mitad y suma daño."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.v = 20.0
        env.registrar_choque_entre_autos()
        self.assertEqual(env.n_choques, 1)
        self.assertAlmostEqual(env.v, 10.0)
        self.assertAlmostEqual(env.dano, 0.5 * 820.0 * 10.0 / 17500.0, places=6)

    def test_choque_con_muro_registra_dano(self) -> None:
        """Pegar el centro fuera del muro choca y registra daño del impacto."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(100.0, lateral=6.0)
        env.paso((0.0, env.v_max))
        self.assertTrue(env.chocado)
        self.assertGreater(env.dano, 0.03)
        self.assertLess(env.dano, 0.06)

    def test_degradacion_v_max(self) -> None:
        """Con D = 0.6 la velocidad se capa a 25·(1 − 0.18) = 20.5 m/s.

        Se usa D = 0.6 (por debajo del umbral de parada obligada 0.7)
        para que el auto no entre solo a pits en la salida (s = 0 es el box).
        """
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        self.assertAlmostEqual(env.v_max_efectivo(), 25.0)
        env.dano = 0.5
        self.assertAlmostEqual(env.v_max_efectivo(), 25.0 * 0.85)
        env.dano = 0.6
        env.v = 25.0
        env.paso((0.0, env.v_max))
        self.assertGreater(env.v, 20.0)
        self.assertLessEqual(env.v, 20.5 + 0.01)

    def test_degradacion_freno(self) -> None:
        """Con D = 0.6 el freno pierde el 30 % de autoridad: en 1 s de
        frenada a fondo el auto dañado sigue por encima de 12.5 m/s y el
        sano baja de 11 m/s. (D = 0.6 < 0.7 para no entrar solo a pits.)"""
        for dano, umbral, mayor in ((0.0, 11.0, False), (0.6, 12.5, True)):
            env = Coches(pista=pista_monaco())
            env.reset(seed=1)
            env.dano = dano
            env.v = 20.0
            for _ in range(60):
                env.paso((0.0, 0.0))
            if mayor:
                self.assertGreater(env.v, umbral)
            else:
                self.assertLess(env.v, umbral)

    def test_degradacion_giro(self) -> None:
        """Con D = 0.6 omega_max baja de 2.2 a 1.67 rad/s: a 8 m/s el giro
        por paso es ~0.028 rad frente a ~0.037 rad sano.
        (D = 0.6 < 0.7 para no entrar solo a pits.)"""
        for dano, umbral, menor in ((0.0, 0.033, False), (0.6, 0.032, True)):
            env = Coches(pista=pista_monaco())
            env.reset(seed=1)
            env.dano = dano
            env.v = 8.0
            rumbo0 = env.rumbo
            env.paso((1.0, 8.0))
            giro = env.rumbo - rumbo0
            if menor:
                self.assertLess(giro, umbral)
            else:
                self.assertGreater(giro, umbral)

    def test_dano_07_fuerza_parada(self) -> None:
        """D = 0.8 con tanque lleno y W = 1.0: debe parar (parada obligada)."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.dano = 0.8
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.debe_parar())
        self.assertTrue(env.decidir_pits())

    def test_dano_10_retira(self) -> None:
        """D >= 1.0 retira el auto: v = 0, terminado, y paso() no lo mueve."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.dano = 0.99
        env.registrar_dano(25.0)
        self.assertEqual(env.dano, 1.0)
        self.assertTrue(env.retirado)
        self.assertTrue(env.terminado())
        self.assertEqual(env.v, 0.0)
        x0, y0, pasos0 = env.x, env.y, env.pasos
        env.paso((0.0, env.v_max))
        self.assertEqual((env.x, env.y), (x0, y0))
        self.assertEqual(env.pasos, pasos0)

    def test_parada_con_reparacion(self) -> None:
        """Comprueba los efectos de las tres tareas cuando la reparación domina."""
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.dano = 0.9
        env.combustible = 20.0
        env.desgaste = 0.4
        x, y, rumbo = env.punto_en_pits(0.0)
        env.x, env.y, env.posicion, env.rumbo = x, y, (x, y), rumbo
        env._s_ultimo = 0.0
        estimado = env.tiempo_parada_estimado()
        self.assertAlmostEqual(estimado, 3.6)
        env.iniciar_parada()
        self.assertEqual(env._parada_fase, "servicio")
        pasos_ini = env.pasos
        for _ in range(120):
            env.paso((0.0, env.v_max))
        self.assertTrue(env.en_parada)
        self.assertEqual(env.desgaste, 1.0)
        self.assertEqual(env.dano, 0.9)
        self.assertAlmostEqual(env.combustible, 100.0, places=9)
        while env.en_parada and env.pasos - pasos_ini < 5000:
            env.paso((0.0, env.v_max))
        self.assertFalse(env.en_parada)
        self.assertEqual(env.paradas_pits, 1)
        t_real = (env.pasos - pasos_ini) * env.DT
        self.assertEqual(t_real, estimado)
        self.assertEqual(env.dano, 0.0)
        self.assertAlmostEqual(env.desgaste, 1.0, places=9)


class TestMuroV1(unittest.TestCase):
    """Interfaz fija del muro v1: 13 entradas, 5 salidas (reglas)."""

    def test_estado_muro_13_entradas(self) -> None:
        """estado_muro() devuelve las 13 entradas con los valores vivos."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        est = env.estado_muro()
        self.assertEqual(
            sorted(est.keys()),
            sorted(
                [
                    "posicion_carrera",
                    "dif_primero",
                    "gas_kg",
                    "vuelta",
                    "vueltas_restantes",
                    "viento_ms",
                    "viento_direccion_grados",
                    "lluvia_mm_h",
                    "nieve_mm_h",
                    "dano",
                    "desgaste",
                    "compuesto",
                    "distancia_pits_m",
                ]
            ),
        )
        self.assertAlmostEqual(est["gas_kg"], 120.0)
        self.assertEqual(est["vuelta"], 0)
        self.assertEqual(est["dano"], 0.0)
        self.assertEqual(est["desgaste"], 1.0)
        self.assertEqual(est["compuesto"], "medio")
        self.assertIsNone(est["posicion_carrera"])
        self.assertAlmostEqual(
            est["distancia_pits_m"], env.distancia_a_entrada_pits()
        )

    def test_decidir_muro_sin_parada(self) -> None:
        """Tanque lleno y sano: no llama a pits."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        dec = env.decidir_muro()
        self.assertFalse(dec["llamar_pits"])
        self.assertAlmostEqual(dec["gas_objetivo_kg"], 120.0)
        self.assertFalse(dec["cambio_ruedas"])
        self.assertEqual(dec["compuesto"], "medio")

    def test_decidir_muro_con_parada(self) -> None:
        """F = 10 kg cerca de la entrada: llama, llena, cambia ruedas."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.combustible = 10.0
        env.colocar_en(env.pista.longitud_total - 40.0)
        dec = env.decidir_muro()
        self.assertTrue(dec["llamar_pits"])
        self.assertAlmostEqual(dec["gas_objetivo_kg"], 120.0)
        self.assertAlmostEqual(dec["tiempo_reparacion_s"], 0.0)
        self.assertTrue(dec["cambio_ruedas"])
        self.assertEqual(dec["compuesto"], "medio")

    def test_decidir_muro_con_dano(self) -> None:
        """D = 0.8: llama a pits con 3.2 s de reparación (k_rep·D)."""
        env = Coches(pista=pista_monaco())
        env.reset(seed=1)
        env.dano = 0.8
        env.colocar_en(env.pista.longitud_total - 40.0)
        dec = env.decidir_muro()
        self.assertTrue(dec["llamar_pits"])
        self.assertAlmostEqual(dec["tiempo_reparacion_s"], 3.2)


class TestCicloPitsTresSalidas(unittest.TestCase):
    """Ciclo completo de boxes con tres salidas (pedales)."""

    def test_ciclo_completo_tres_salidas(self) -> None:
        """El auto entra, para, sale y sigue con acciones de tres mandos.

        m5(e): con (steer, u, b) el ambiente toma el control en el carril
        igual que con dos salidas: una parada, salida limpia, sin choques.
        """
        env = Coches(pista=pista_monaco(), max_pasos=60000)
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.entrar_pits())
        while not env.en_parada and env.pasos < 5000 and not env.terminado():
            env.paso((0.0, 1.0, 0.0))
        self.assertTrue(env.en_parada, "el auto debe detenerse en el box")
        while env.en_pits and env.pasos < 20000 and not env.terminado():
            env.paso((0.0, 1.0, 0.0))
        self.assertFalse(env.en_pits)
        self.assertEqual(env.paradas_pits, 1)
        self.assertFalse(env.chocado)
        self.assertFalse(env.estancado)

    def test_parada_duracion_cero_tres_salidas(self) -> None:
        """La parada de duración cero cuenta sin detener el auto y devuelve None.

        m5(e): sin cambio de ruedas, sin reparación y con el objetivo de
        combustible por debajo de la carga, la parada dura cero pasos: se
        registra al llegar al box sin pasar por en_parada, el paso continúa
        frenando a fondo desde la velocidad de llegada y el auto sale limpio.
        """
        env = Coches(
            pista=pista_monaco(), max_pasos=60000, cambio_ruedas=False,
            reparar_en_parada=False, gas_objetivo_frac=0.5,
        )
        env.reset(seed=1)
        env.colocar_en(env.pista.longitud_total - 40.0)
        self.assertTrue(env.entrar_pits())
        vio_parada = False
        v_llegada = None
        while env.pasos < 5000 and not env.terminado():
            v_antes = env.v
            env.paso((0.0, 1.0, 0.0))
            vio_parada = vio_parada or env.en_parada
            if env.paradas_pits == 1:
                v_llegada = env.v
                self.assertLess(env.v, v_antes)
                break
        self.assertIsNotNone(v_llegada, "el auto debe llegar al box")
        self.assertFalse(vio_parada, "la parada de duración cero no detiene el auto")
        self.assertFalse(env.en_parada)
        while env.en_pits and env.pasos < 20000 and not env.terminado():
            env.paso((0.0, 1.0, 0.0))
        self.assertFalse(env.en_pits)
        self.assertEqual(env.paradas_pits, 1)
        self.assertFalse(env.chocado)
        self.assertFalse(env.estancado)


if __name__ == "__main__":
    unittest.main()


class TestPitsActivo(unittest.TestCase):
    """Flag `pits_activo=False`: subsistema apagado (física pre-v3)."""

    def test_sin_pits_activo_no_entra_solo(self) -> None:
        """Con F < 30 en el box, paso() no entra solo si pits_activo=False."""
        env = Coches(pits_activo=False)
        env.reset(seed=1)
        env.combustible = 5.0
        env.v = 10.0
        env.paso((0.0, env.v_max))
        self.assertFalse(env.en_pits)
        self.assertEqual(env.paradas_pits, 0)

    def test_sin_pits_activo_no_hay_dano(self) -> None:
        """Con pits_activo=False, registrar_dano() no acumula nada."""
        env = Coches(pits_activo=False)
        env.reset(seed=1)
        self.assertEqual(env.registrar_dano(25.0), 0.0)
        self.assertEqual(env.dano, 0.0)
        self.assertFalse(env.retirado)
        self.assertFalse(env.entrar_pits())
