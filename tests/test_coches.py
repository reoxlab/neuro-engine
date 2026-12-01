"""Pruebas unitarias y de humo para el ambiente de coches (neuro_engine.ambientes.coches)."""

import math
import unittest
import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.entrenar import entrenar
from neuro_engine.evolucion import ConfigEvolucion


class TestCochesBasico(unittest.TestCase):
    """Verifica dimensiones, observaciones iniciales y mapeo de acciones."""

    def test_dimensiones_observacion_y_accion(self) -> None:
        """Comprueba parámetros (v4: 98), rango de observación (13) y acción."""
        env = Coches()
        self.assertEqual(env.red.n_parametros, 98)
        self.assertEqual(env.n_entradas, 13)

        env.reset(seed=10)
        obs = env.observacion()
        self.assertEqual(obs.shape, (13,))
        self.assertTrue(np.all(obs >= 0.0))
        self.assertTrue(np.all(obs <= 1.0))

        steer, v_target = env.accion_desde_salida(np.array([0.0, 0.0]))
        self.assertAlmostEqual(steer, 0.0, places=9)
        self.assertAlmostEqual(
            v_target,
            (env.v_rev + env.v_max) / 2.0,
            places=9,
        )


class TestCochesEpisodio(unittest.TestCase):
    """Verifica ejecución de episodios y estructura de la telemetría."""

    def test_episodio_con_genoma_aleatorio(self) -> None:
        """Un episodio termina en <= max_pasos con aptitud finita y claves completas."""
        max_pasos = 600
        env = Coches(max_pasos=max_pasos)
        rng = np.random.default_rng(42)
        genoma = env.red.genoma_aleatorio(rng)

        res = env.ejecutar_episodio(genoma, max_pasos=max_pasos, seed=42)

        self.assertTrue(env.terminado())
        self.assertLessEqual(res["pasos"], max_pasos)
        self.assertTrue(math.isfinite(res["aptitud"]))
        self.assertGreaterEqual(res["aptitud"], 0.0)

        claves_esperadas = {
            "aptitud",
            "v_max",
            "t_aceleracion",
            "t_frenada",
            "progreso",
            "pasos",
            "vueltas",
            "chocado",
            "estancado",
        }
        self.assertTrue(claves_esperadas.issubset(res["telemetria"].keys()))


class TestCochesDeterminismo(unittest.TestCase):
    """Verifica reproducibilidad exacta entre episodios idénticos."""

    def test_episodios_identicos_misma_semilla(self) -> None:
        """Dos corridas con el mismo genoma y semilla producen la misma trayectoria."""
        env = Coches()
        rng = np.random.default_rng(7)
        genoma = env.red.genoma_aleatorio(rng)

        res1 = env.ejecutar_episodio(
            genoma,
            max_pasos=300,
            registrar_trayectoria=True,
            seed=100,
        )
        res2 = env.ejecutar_episodio(
            genoma,
            max_pasos=300,
            registrar_trayectoria=True,
            seed=100,
        )

        self.assertEqual(res1["aptitud"], res2["aptitud"])
        self.assertEqual(res1["pasos"], res2["pasos"])
        self.assertEqual(res1["trayectoria"], res2["trayectoria"])


class TestCochesFisica(unittest.TestCase):
    """Verifica propiedades físicas básicas de aceleración y giro a baja velocidad."""

    def test_aceleracion_en_linea_recta(self) -> None:
        """Aplicar (0.0, v_max) durante 60 pasos incrementa v y avanza en +X."""
        env = Coches()
        env.reset(seed=1)
        x_ini = env.x

        for _ in range(60):
            env.paso((0.0, env.v_max))

        self.assertGreater(env.v, env.v_min)
        self.assertGreater(env.x, x_ini)

    def test_giro_atenuado_a_velocidad_baja(self) -> None:
        """Con acción (1.0, v_min) a baja velocidad, el rumbo cambia menos de 0.5 rad."""
        env = Coches(v_min=0.2)
        env.reset(seed=1)
        rumbo_ini = env.rumbo

        for _ in range(60):
            env.paso((1.0, env.v_min))

        cambio_rumbo = abs(env.rumbo - rumbo_ini)
        self.assertLess(cambio_rumbo, 0.5)

    def test_giro_atenuado_por_defecto(self) -> None:
        """Con los defaults (v_min=2.0, v_giro_ref=8.0), 60 pasos giran < 0.7 rad."""
        env = Coches()
        env.reset(seed=1)
        rumbo_ini = env.rumbo

        for _ in range(60):
            env.paso((1.0, env.v_min))

        cambio_rumbo = abs(env.rumbo - rumbo_ini)
        self.assertLess(cambio_rumbo, 0.7)

    def test_t_aceleracion_y_t_frenada(self) -> None:
        """Acelerar a v_max y luego frenar a v_min registra t_aceleracion y t_frenada."""
        env = Coches()
        env.reset(seed=1)

        # Acelera recto en la recta de salida hasta alcanzar >= 50 % de v_max
        # y obtener t_aceleracion no nulo.
        for _ in range(120):
            env.paso((0.0, env.v_max))
            if env.terminado():
                break

        tel_acel = env.telemetria()
        self.assertIsNotNone(tel_acel["t_aceleracion"])
        self.assertGreater(tel_acel["t_aceleracion"], 0.0)
        self.assertLess(tel_acel["t_aceleracion"], 5.0)

        # Frena hasta que se registre t_frenada.
        for _ in range(120):
            env.paso((0.0, env.v_min))
            if env.t_frenada is not None or env.terminado():
                break

        tel_fren = env.telemetria()
        self.assertIsNotNone(tel_fren["t_frenada"])
        self.assertIsInstance(tel_fren["t_frenada"], float)
        self.assertGreaterEqual(tel_fren["t_frenada"], 0.0)


class TestCochesReversaYProgreso(unittest.TestCase):
    """Pruebas de regresión contra farmeo en reversa (H1), stall y progreso legítimo."""

    @staticmethod
    def _pure_pursuit_steer(env: Coches, s_objetivo: float) -> float:
        """Calcula la dirección pure pursuit hacia el punto de pista en s_objetivo."""
        tx, ty, _ = env.pista.punto_en(s_objetivo)
        ang_obj = math.atan2(ty - env.y, tx - env.x)
        diff = math.atan2(
            math.sin(ang_obj - env.rumbo),
            math.cos(ang_obj - env.rumbo),
        )
        return float(max(-1.0, min(1.0, 2.0 * diff)))

    def test_reversa_desde_salida_no_farmea(self) -> None:
        """Sonda H1-1: conducir en reversa desde s = L - 25 no acredita progreso."""
        env = Coches()
        env.reset(seed=1)
        longitud = env.pista.longitud_total
        x, y, tangente = env.pista.punto_en(longitud - 25.0)
        env.x = x
        env.y = y
        env.posicion = (x, y)
        env.rumbo = tangente + math.pi
        env.v = 2.0

        for _ in range(400):
            if env.terminado():
                break
            env.paso((0.0, 25.0))

        self.assertLessEqual(env.s_total, 1.0)
        self.assertLess(env.aptitud(), 10.0)
        self.assertEqual(env.vueltas, 0)

    def test_stall_en_reversa(self) -> None:
        """Un coche en reversa sin avance hacia adelante termina estancado."""
        env = Coches(stall_pasos=10)
        env.reset(seed=1)
        longitud = env.pista.longitud_total
        x, y, tangente = env.pista.punto_en(longitud - 25.0)
        env.x = x
        env.y = y
        env.posicion = (x, y)
        env.rumbo = tangente + math.pi
        env.v = 2.0

        for _ in range(50):
            if env.terminado():
                break
            env.paso((0.0, 25.0))

        self.assertTrue(env.estancado)

    def test_reversa_tras_una_vuelta_no_farmea(self) -> None:
        """Sonda H1-2: dar la vuelta tras 1 vuelta legítima congela s_total y estanca."""
        env = Coches()
        env.reset(seed=1)
        x, y, tangente = env.pista.punto_en(5.0)
        env.x = x
        env.y = y
        env.posicion = (x, y)
        env.rumbo = tangente + math.pi
        env.v = 2.0
        env.s_total = 416.0
        env.s_max = 416.0
        env.vueltas = 1
        env._s_ultimo = 5.0

        for _ in range(1500):
            if env.terminado():
                break
            s, _, _ = env.pista.proyectar(env.x, env.y)
            steer = self._pure_pursuit_steer(env, s - 8.0)
            env.paso((steer, 12.0))

        self.assertLessEqual(env.aptitud(), 917.0)
        self.assertLessEqual(env.s_total, 417.0)
        self.assertEqual(env.vueltas, 1)
        self.assertTrue(env.estancado)

    def test_vuelta_legitima_cruce_de_meta(self) -> None:
        """Cruzar la meta alineado hacia adelante acredita vuelta y distancia."""
        env = Coches()
        env.reset(seed=1)
        longitud = env.pista.longitud_total
        x, y, tangente = env.pista.punto_en(longitud - 5.0)
        env.x = x
        env.y = y
        env.posicion = (x, y)
        env.rumbo = tangente
        env._s_ultimo = longitud - 5.0
        env.s_total = 400.0
        env.vueltas = 0

        for _ in range(120):
            if env.terminado():
                break
            env.paso((0.0, 12.0))

        self.assertEqual(env.vueltas, 1)
        self.assertGreaterEqual(env.s_total, 411.0)

    def test_progreso_hacia_adelante_pure_pursuit(self) -> None:
        """Conducción legítima hacia adelante acumula s_total > 50 m y aptitud coherente."""
        env = Coches()
        env.reset(seed=1)

        for _ in range(900):
            if env.terminado():
                break
            s, _, _ = env.pista.proyectar(env.x, env.y)
            steer = self._pure_pursuit_steer(env, s + 8.0)
            env.paso((steer, 12.0))

        self.assertGreater(env.s_total, 50.0)
        self.assertAlmostEqual(
            env.aptitud(),
            env.s_total + env.bonus_vuelta * env.vueltas,
            places=6,
        )


class TestCochesMaxPasos(unittest.TestCase):
    """Verifica que ambiente.max_pasos es la única fuente de verdad (M4)."""

    def test_ejecutar_episodio_usa_default_del_ambiente(self) -> None:
        """Sin max_pasos explícito, Coches() corre hasta <= 1500 y termina en True."""
        env = Coches()
        rng = np.random.default_rng(17)
        genoma = env.red.genoma_aleatorio(rng)

        res = env.ejecutar_episodio(genoma, seed=17)

        self.assertTrue(env.terminado())
        self.assertLessEqual(res["pasos"], 1500)
        self.assertEqual(env.max_pasos, 1500)

    def test_ejecutar_episodio_override_max_pasos(self) -> None:
        """Un override explícito fija env.max_pasos y deja terminado() en True."""
        env = Coches()
        rng = np.random.default_rng(17)
        genoma = env.red.genoma_aleatorio(rng)

        res = env.ejecutar_episodio(genoma, max_pasos=100, seed=17)

        self.assertTrue(env.terminado())
        self.assertLessEqual(res["pasos"], 100)
        self.assertEqual(env.max_pasos, 100)

    def test_entrenar_sin_max_pasos_usa_default_del_ambiente(self) -> None:
        """entrenar() sin max_pasos sobre Coches() registra max_pasos == 1500."""
        env = Coches()
        cfg = ConfigEvolucion(
            tam_poblacion=6,
            n_elites=1,
            n_exploradores=1,
            torneo_k=2,
        )
        resultado = entrenar(
            env,
            cfg,
            generaciones=2,
            semilla=7,
            verbose=False,
        )
        self.assertEqual(resultado["meta"]["max_pasos"], 1500)


class TestEntrenamientoSmoke(unittest.TestCase):
    """Prueba de humo del ciclo evolutivo completo sobre Coches."""

    def test_entrenamiento_corto_coches(self) -> None:
        """Comprueba historial, elitismo monótono, aptitud positiva y mejor genoma."""
        env = Coches()
        cfg = ConfigEvolucion(
            tam_poblacion=20,
            n_elites=2,
            n_exploradores=1,
            torneo_k=2,
        )

        resultado = entrenar(
            env,
            cfg,
            generaciones=5,
            semilla=123,
            max_pasos=600,
            verbose=False,
        )

        historial = resultado["historial"]
        self.assertEqual(len(historial), 5)

        maximos = [entrada["max"] for entrada in historial]
        for g in range(len(maximos) - 1):
            self.assertLessEqual(maximos[g], maximos[g + 1])

        self.assertGreater(resultado["mejor_aptitud"], 0.0)
        self.assertEqual(len(resultado["mejor_genoma"]), 98)


if __name__ == "__main__":
    unittest.main()
