"""Pruebas unitarias y de humo para el ambiente de coches (neuro_engine.ambientes.coches)."""

import math
import unittest
import numpy as np

from neuro_engine.ambientes.coches import Coches, N_PARAMETROS_V5
from neuro_engine.carrera import Carrera
from neuro_engine.entrenar import entrenar
from neuro_engine.evolucion import ConfigEvolucion


class TestCochesBasico(unittest.TestCase):
    """Verifica dimensiones, observaciones iniciales y mapeo de acciones."""

    def test_dimensiones_observacion_y_accion(self) -> None:
        """Comprueba los 105 parámetros, 13 entradas y tres mandos. Devuelve None."""
        env = Coches()
        self.assertEqual(env.red.n_parametros, N_PARAMETROS_V5)
        self.assertEqual(env.n_entradas, 13)

        env.reset(seed=10)
        obs = env.observacion()
        self.assertEqual(obs.shape, (13,))
        self.assertTrue(np.all(obs >= 0.0))
        self.assertTrue(np.all(obs <= 1.0))

        self.assertEqual(env.accion_desde_salida(np.zeros(3)), (0.0, 0.5, 0.5))


class TestCochesPedales(unittest.TestCase):
    """Comprueba la física y la compatibilidad de los pedales separados."""

    def test_freno_sin_consumo_de_acelerador(self) -> None:
        """Comprueba el consumo en kg al frenar con u=0 y devuelve None.

        M1: con u=0 no se cobra c1, pero c0 sí escala con factor_masa
        (el test anterior fijaba el esperado sin factor_masa y enmascaraba
        que el consumo con pedales ignoraba la masa).
        """
        coche = Coches(pits_activo=False, c1=10.0)
        coche.v = 12.0
        combustible = coche.combustible
        factor_masa = (coche.m_base + combustible) / coche.m_base
        coche.paso((0.0, 0.0, 0.7))
        esperado = (coche.c0 * factor_masa + coche.c2 * coche.v**2) * coche.DT
        self.assertAlmostEqual(combustible - coche.combustible, esperado, places=12)

    def test_consumo_pedales_escala_con_masa(self) -> None:
        """Comprueba que c1 escala con factor_masa a pleno gas y devuelve None.

        M1: con u=1, el consumo es (c0 + c1) * factor_masa + c2 * v².
        """
        coche = Coches(pits_activo=False, c1=10.0, k_arrastre=0.0)
        coche.v = 0.0
        combustible = coche.combustible
        factor_masa = (coche.m_base + combustible) / coche.m_base
        coche.paso((0.0, 1.0, 0.0))
        esperado = ((coche.c0 + coche.c1) * factor_masa + coche.c2 * coche.v**2) * coche.DT
        self.assertAlmostEqual(combustible - coche.combustible, esperado, places=12)

    def test_pedal_modula_deceleracion(self) -> None:
        """Comprueba que la deceleración crece con b en todo el recorrido.

        M3: con F_freno_max = 1.2 * m_base * G el pedal ya no satura en
        b~0.14; cada escalón de b frena más que el anterior.
        """
        coche = Coches(pits_activo=False, k_arrastre=0.0)
        perdidas = []
        for b in (0.2, 0.4, 0.6, 0.8, 1.0):
            coche.v = 20.0
            coche.paso((0.0, 0.0, b))
            perdidas.append(20.0 - coche.v)
        for anterior, siguiente in zip(perdidas, perdidas[1:]):
            self.assertLess(anterior, siguiente)

    def test_reversa_forzada_no_cobra_acelerador(self) -> None:
        """Comprueba que en reversa forzada no se cobra c1 y devuelve None.

        m1: con b=1.0 y v=0, integrar_pedales ignora u; el consumo no
        debe incluir c1 aunque la red pida u=1.
        """
        coche = Coches(pits_activo=False, c1=10.0, k_arrastre=0.0)
        coche.v = 0.0
        combustible = coche.combustible
        factor_masa = (coche.m_base + combustible) / coche.m_base
        coche.paso((0.0, 1.0, 1.0))
        self.assertLess(coche.v, 0.0)
        esperado = (coche.c0 * factor_masa + coche.c2 * coche.v**2) * coche.DT
        self.assertAlmostEqual(combustible - coche.combustible, esperado, places=12)

    def test_reversa_sin_salto(self) -> None:
        """Comprueba que engranar reversa no salta la velocidad y devuelve None.

        m2: con 0 < v <= 0.1, la reversa arranca desde v (v - frenada·dt),
        sin el salto de hasta 0.1 m/s del min(0, v) anterior.
        """
        coche = Coches(pits_activo=False, k_arrastre=0.0)
        coche.v = 0.05
        coche.paso((0.0, 0.0, 1.0))
        self.assertAlmostEqual(coche.v, 0.05 - coche.G * coche.DT, places=9)

    def test_muro_v3_con_legacy_usa_entradas_reales(self) -> None:
        """Comprueba que el tope cuenta las entradas reales y devuelve None.

        m-rev1: con legacy (8 entradas) y h=5 el motor real son 57
        parámetros (no 82): 57 + 25 del muro = 82 <= 98, así que cabe.
        """
        coche = Coches(legacy=True, muro="v3", n_oculta=5)
        self.assertEqual(coche.n_parametros, 57)
        self.assertEqual(coche.capas, [8, 5, 2])

    def test_llegada_al_box_frena_a_fondo(self) -> None:
        """Comprueba que _accion_pits devuelve freno a fondo en el box.

        m3: con pedales, al llegar al box la acción es (steer, 0, 1) para
        que el auto frene si la parada dura cero pasos.
        """
        coche = Coches()
        coche._pits_recorrido = coche.pit_box_progreso - 0.5
        _, u, b = coche._accion_pits((0.5, 1.0, 0.0))
        self.assertEqual(u, 0.0)
        self.assertEqual(b, 1.0)

    def test_freno_parcial_detiene_sin_invertir(self) -> None:
        """Comprueba que b=0.5 detiene el auto con u=0 y devuelve None."""
        coche = Coches(pits_activo=False)
        coche.v = 2.0
        for _ in range(30):
            anterior = coche.v
            coche.paso((0.0, 0.0, 0.5))
            self.assertLessEqual(coche.v, anterior)
            self.assertGreaterEqual(coche.v, 0.0)
        self.assertEqual(coche.v, 0.0)

    def test_freno_a_fondo_activa_reversa(self) -> None:
        """Comprueba el límite de −3 m/s con freno sostenido y devuelve None."""
        coche = Coches(pits_activo=False, k_arrastre=0.0)
        for _ in range(35):
            coche.paso((0.0, 0.0, 1.0))
        self.assertEqual(coche.v, -3.0)
        coche.paso((0.0, 0.0, 0.5))
        self.assertGreater(coche.v, -3.0)

    def test_pedales_del_carril_de_pits(self) -> None:
        """Comprueba freno en el carril y al acercarse al box. Devuelve None."""
        coche = Coches()
        coche.v = coche.pit_v_max + 2.0
        _, u, b = coche._accion_pits((0.5, 1.0, 0.0))
        self.assertEqual(u, 0.0)
        self.assertGreater(b, 0.0)
        coche.v = coche.pit_v_max - 2.0
        _, u, b = coche._accion_pits((0.5, 0.0, 1.0))
        self.assertGreater(u, 0.0)
        self.assertEqual(b, 0.0)
        coche._pits_recorrido = coche.pit_box_progreso - 2.0
        _, u, b = coche._accion_pits((0.5, 1.0, 0.0))
        self.assertEqual(u, 0.0)
        self.assertGreater(b, 0.0)

    def test_expansion_conserva_las_dos_primeras_salidas(self) -> None:
        """Comprueba capas, mandos equivalentes y freno inicial. Devuelve None."""
        anterior, nuevo = Coches(n_salidas=2), Coches()
        rng = np.random.default_rng(37)
        genoma = rng.normal(size=anterior.red.n_parametros)
        expandido = nuevo.adaptar_genoma(genoma)
        np.testing.assert_array_equal(genoma[:84], expandido[:84])
        for obs in rng.uniform(size=(5, nuevo.n_entradas)):
            salida_anterior = anterior.red.forward(genoma, obs)
            salida_nueva = nuevo.red.forward(expandido, obs)
            np.testing.assert_array_equal(salida_anterior, salida_nueva[:2])
            steer, velocidad_objetivo = anterior.accion_desde_salida(salida_anterior)
            steer_nuevo, u, b = nuevo.accion_desde_salida(salida_nueva)
            self.assertEqual(steer_nuevo, steer)
            self.assertAlmostEqual(
                u, (velocidad_objetivo - anterior.v_rev) / (anterior.v_max - anterior.v_rev)
            )
            self.assertAlmostEqual(b, 0.002472623, places=9)

    def test_genoma_legacy_corre_en_escalar_y_flota(self) -> None:
        """Corre diez pasos con un genoma sintético de 98 y devuelve None."""
        genoma = np.zeros(98)
        pista = Coches().pista
        escalar = Carrera(pista, [genoma], max_pasos=10, pits_activo=False)
        lote = Carrera(pista, [genoma], max_pasos=10, pits_activo=False, usar_flota=True)
        for _ in range(10):
            escalar.paso()
            lote.paso()
        self.assertEqual(escalar.coches[0].capas, [13, 6, 2])
        self.assertEqual(lote.salidas[0].shape, (2,))
        self.assertEqual(lote.coches[0].pasos, 10)
        self.assertGreater(escalar.coches[0].v, 0.0)
        self.assertAlmostEqual(escalar.coches[0].v, lote.coches[0].v, places=12)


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
        self.assertEqual(len(resultado["mejor_genoma"]), N_PARAMETROS_V5)


if __name__ == "__main__":
    unittest.main()
