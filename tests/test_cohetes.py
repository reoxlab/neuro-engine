"""Pruebas de los niveles de cohetes: base, torre, invertido y viento."""

import math
import unittest

import numpy as np

from neuro_engine.ambientes.cohetes import (
    ALTURA_TORRE,
    ANCHO_TORRE,
    VIENTO_NIVEL,
    Cohetes,
)


def _caer_hasta_fin(env: Cohetes, accion: tuple[float, float] = (0.0, 0.0)) -> None:
    """Avanza el episodio con una acción fija hasta que termina."""
    for _ in range(env.max_pasos):
        if env.terminado():
            break
        env.paso(accion)


class TestCohetesNiveles(unittest.TestCase):
    """Niveles del ambiente de cohetes (torre, invertido, viento)."""

    def test_viento_cero_reproduce_base_bit_a_bit(self) -> None:
        """Con viento=0.0 la trayectoria y la aptitud son idénticas al base."""
        genoma = np.zeros(82, dtype=np.float64)
        base = Cohetes()
        res_base = base.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        con_viento_cero = Cohetes(nivel="viento", viento=0.0)
        res_cero = con_viento_cero.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        self.assertEqual(res_base["aptitud"], res_cero["aptitud"])
        # La telemetría solo difiere en la clave "nivel" (base vs viento).
        tel_base = {k: v for k, v in res_base["telemetria"].items() if k != "nivel"}
        tel_cero = {k: v for k, v in res_cero["telemetria"].items() if k != "nivel"}
        self.assertEqual(tel_base, tel_cero)
        self.assertEqual(res_base["trayectoria"], res_cero["trayectoria"])

    def test_viento_distinto_de_cero_desvia(self) -> None:
        """Con viento lateral la trayectoria se desplaza hacia +x."""
        genoma = np.zeros(82, dtype=np.float64)
        sin_viento = Cohetes(nivel="viento", viento=0.0)
        res_sin = sin_viento.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        con_viento = Cohetes(nivel="viento", viento=VIENTO_NIVEL)
        res_con = con_viento.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        # Con empuje fijo (genoma cero -> empuje 0.5, giro 0) el viento
        # desplaza toda la trayectoria hacia +x.
        self.assertNotEqual(res_sin["trayectoria"], res_con["trayectoria"])
        x_final_sin = float(res_sin["trayectoria"][-1][0])
        x_final_con = float(res_con["trayectoria"][-1][0])
        self.assertGreater(x_final_con, x_final_sin)

    def test_viento_acelera_vx_paso_a_paso(self) -> None:
        """Cada paso con viento suma viento*DT a vx respecto al caso sin viento."""
        env_sin = Cohetes(nivel="viento", viento=0.0)
        env_con = Cohetes(nivel="viento", viento=VIENTO_NIVEL)
        env_sin.reset(seed=3)
        env_con.reset(seed=3)
        env_sin.y = 100.0
        env_con.y = 100.0
        for _ in range(60):
            env_sin.paso((0.0, 0.0))
            env_con.paso((0.0, 0.0))
        self.assertAlmostEqual(env_sin.vx, env_con.vx - VIENTO_NIVEL * 60 * env_sin.DT)
        self.assertGreater(env_con.x, env_sin.x)

    def test_viento_solo_actua_en_nivel_viento(self) -> None:
        """En el nivel base, viento=3.0 no desvía nada respecto a viento=0.0."""
        genoma = np.zeros(82, dtype=np.float64)
        sin_viento = Cohetes(nivel="base", viento=0.0)
        res_sin = sin_viento.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        con_viento = Cohetes(nivel="base", viento=VIENTO_NIVEL)
        res_con = con_viento.ejecutar_episodio(
            genoma, seed=42, registrar_trayectoria=True
        )
        self.assertEqual(res_sin["aptitud"], res_con["aptitud"])
        self.assertEqual(res_sin["trayectoria"], res_con["trayectoria"])
        # La telemetría solo difiere en la clave "viento" (valor declarado,
        # no aplicado fuera del nivel "viento").
        tel_sin = {k: v for k, v in res_sin["telemetria"].items() if k != "viento"}
        tel_con = {k: v for k, v in res_con["telemetria"].items() if k != "viento"}
        self.assertEqual(tel_sin, tel_con)

    def test_torre_aterriza_sobre_la_cara_superior(self) -> None:
        """Descendiendo sobre la torre, aterriza a ALTURA_TORRE y no al suelo."""
        env = Cohetes(nivel="torre")
        env.reset(seed=5)
        env.x = 0.0
        env.y = ALTURA_TORRE + 1.0
        env.vx = 0.0
        env.vy = -1.0
        env.angulo = 0.0
        _caer_hasta_fin(env)
        self.assertTrue(env.aterrizado)
        self.assertEqual(env.y, ALTURA_TORRE)
        self.assertTrue(env.telemetria()["aterrizado_en_torre"])
        self.assertEqual(env.distancia_final, 0.0)
        # Misma fórmula de aptitud que el base, con distancia 0.
        self.assertAlmostEqual(
            env.aptitud(),
            1000.0 - 25.0 * float(env.velocidad_impacto or 0.0),
            places=6,
        )

    def test_torre_ancho_limite(self) -> None:
        """Dentro del ancho (6 m) aterriza en la torre; fuera, cae al suelo."""
        dentro = Cohetes(nivel="torre")
        dentro.reset(seed=5)
        dentro.x = ANCHO_TORRE / 2.0 - 0.1
        dentro.y = ALTURA_TORRE + 1.0
        dentro.vx = 0.0
        dentro.vy = -1.0
        dentro.angulo = 0.0
        _caer_hasta_fin(dentro)
        self.assertTrue(dentro.aterrizado)

        fuera = Cohetes(nivel="torre")
        fuera.reset(seed=5)
        fuera.x = ANCHO_TORRE / 2.0 + 0.5
        fuera.y = ALTURA_TORRE + 1.0
        fuera.vx = 0.0
        fuera.vy = -1.0
        fuera.angulo = 0.0
        _caer_hasta_fin(fuera)
        self.assertFalse(fuera.aterrizado)
        self.assertTrue(fuera.estrellado)
        self.assertEqual(fuera.y, 0.0)
        self.assertEqual(fuera.aptitud(), -100.0)

    def test_torre_entrada_lateral_no_aterriza(self) -> None:
        """Entrar por el lado, por debajo de la cara superior, no aterriza."""
        env = Cohetes(nivel="torre")
        env.reset(seed=5)
        env.x = 3.5
        env.y = 10.0
        env.vx = -5.0
        env.vy = -1.0
        env.angulo = 0.0
        _caer_hasta_fin(env)
        self.assertFalse(env.aterrizado)
        self.assertTrue(env.estrellado)
        self.assertEqual(env.y, 0.0)
        self.assertEqual(env.aptitud(), -100.0)

    def test_torre_desde_debajo_no_aterriza(self) -> None:
        """Un cohete ya bajo la cara superior, descendiendo, no aterriza."""
        env = Cohetes(nivel="torre")
        env.reset(seed=5)
        env.x = 0.0
        env.y = 5.0
        env.vx = 0.0
        env.vy = -1.0
        env.angulo = 0.0
        _caer_hasta_fin(env)
        self.assertFalse(env.aterrizado)
        self.assertTrue(env.estrellado)
        self.assertEqual(env.y, 0.0)
        self.assertEqual(env.aptitud(), -100.0)

    def test_torre_suelo_fuera_no_es_aterrizaje(self) -> None:
        """Tocar el suelo fuera de la torre es un choque, no un aterrizaje."""
        env = Cohetes(nivel="torre")
        env.reset(seed=5)
        env.x = 20.0
        env.y = ALTURA_TORRE + 1.0
        env.vx = 0.0
        env.vy = -5.0
        env.angulo = 0.0
        _caer_hasta_fin(env)
        self.assertFalse(env.aterrizado)
        self.assertTrue(env.estrellado)
        self.assertEqual(env.aptitud(), -100.0)

    def test_invertido_arranca_boca_abajo(self) -> None:
        """El nivel invertido arranca con ángulo ~pi (boca abajo)."""
        env = Cohetes(nivel="invertido")
        env.reset(seed=11)
        self.assertAlmostEqual(abs(env.angulo), math.pi, delta=0.31)
        base = Cohetes()
        base.reset(seed=11)
        self.assertLessEqual(abs(base.angulo), 0.3)
        # Misma semilla: x y vx iniciales coinciden con el base.
        self.assertEqual(env.x, base.x)
        self.assertEqual(env.vx, base.vx)

    def test_invertido_puede_recuperar_y_aterrizar(self) -> None:
        """Girando a mano desde invertido, el cohete endereza y aterriza."""
        env = Cohetes(nivel="invertido")
        env.reset(seed=11)
        env.x = 0.0
        env.y = 60.0
        env.vx = 0.0
        env.vy = 0.0
        # Giro sostenido hasta enderezar (ángulo cerca de 0), luego descenso.
        for _ in range(600):
            if env.terminado():
                break
            giro = -1.0 if env.angulo > 0.05 else (1.0 if env.angulo < -0.05 else 0.0)
            empuje = 0.8 if abs(env.angulo) < 0.5 and env.vy < -2.0 else 0.0
            env.paso((empuje, giro))
        _caer_hasta_fin(env, (0.0, 0.0))
        self.assertTrue(env.aterrizado)
        self.assertLess(abs(env.angulo_final or 99.0), 0.5)

    def test_nivel_invalido_rechazado(self) -> None:
        """Un nivel desconocido lanza ValueError al construir el ambiente."""
        with self.assertRaises(ValueError):
            Cohetes(nivel="luna")

    def test_telemetria_lleva_nivel_y_viento(self) -> None:
        """La telemetría identifica el nivel y el viento aplicado."""
        env = Cohetes(nivel="viento", viento=VIENTO_NIVEL)
        env.reset(seed=2)
        tel = env.telemetria()
        self.assertEqual(tel["nivel"], "viento")
        self.assertEqual(tel["viento"], VIENTO_NIVEL)
        self.assertFalse(tel["aterrizado_en_torre"])

    def test_sin_atributo_viento(self) -> None:
        """El ambiente no expone ``viento`` como atributo (es ``viento_lateral``).

        Si alguien añadiera ``self.viento`` como float, ``entrenar.py`` haría
        ``.semilla`` sobre un float al leer ``ambiente.viento``.
        """
        env = Cohetes()
        self.assertFalse(hasattr(env, "viento"))


if __name__ == "__main__":
    unittest.main()
