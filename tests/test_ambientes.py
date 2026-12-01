"""Pruebas de humo para los ambientes adicionales y determinismo global."""

import math
import unittest
import numpy as np

from neuro_engine.ambientes.coches import Coches
from neuro_engine.ambientes.cohetes import Cohetes
from neuro_engine.ambientes.naves import Naves
from neuro_engine.ambientes.serpientes import Serpientes
from neuro_engine.ambientes.voladores import Voladores
from neuro_engine.entrenar import entrenar
from neuro_engine.evolucion import ConfigEvolucion

_CLAVES_TELEMETRIA_BASE = {
    "aptitud",
    "v_max",
    "t_aceleracion",
    "t_frenada",
    "progreso",
    "pasos",
}


class TestAmbientesSmoke(unittest.TestCase):
    """Verifica interfaz, dimensiones y episodio básico de Cohetes, Voladores, Serpientes y Naves."""

    def test_smoke_cuatro_ambientes(self) -> None:
        """Ejecuta un episodio determinista en cada uno de los cuatro ambientes."""
        especificaciones = [
            (Cohetes, 82, 7, 101),
            (Voladores, 49, 6, 202),
            (Serpientes, 124, 10, 303),
            (Naves, 69, 7, 404),
        ]

        for clase_env, params_esperados, entradas_esperadas, semilla in especificaciones:
            with self.subTest(ambiente=clase_env.__name__):
                env = clase_env()
                self.assertEqual(env.red.n_parametros, params_esperados)
                self.assertEqual(env.n_entradas, entradas_esperadas)

                env.reset(seed=semilla)
                obs = env.observacion()
                self.assertEqual(obs.shape, (entradas_esperadas,))

                rng = np.random.default_rng(semilla)
                genoma = env.red.genoma_aleatorio(rng)
                res = env.ejecutar_episodio(genoma, max_pasos=600, seed=semilla)

                self.assertTrue(math.isfinite(res["aptitud"]))
                telemetria = env.telemetria()
                self.assertTrue(_CLAVES_TELEMETRIA_BASE.issubset(telemetria.keys()))
                self.assertEqual(env.observacion().shape, (entradas_esperadas,))


class TestDeterminismoGlobal(unittest.TestCase):
    """Verifica el determinismo de extremo a extremo del entrenador."""

    def test_misma_semilla_y_semilla_distinta(self) -> None:
        """Misma semilla produce historiales idénticos; semilla distinta difiere."""
        cfg = ConfigEvolucion(
            tam_poblacion=10,
            n_elites=2,
            n_exploradores=1,
            torneo_k=2,
        )

        res_a = entrenar(
            Coches(),
            cfg,
            generaciones=3,
            semilla=55,
            max_pasos=300,
            verbose=False,
        )
        res_b = entrenar(
            Coches(),
            cfg,
            generaciones=3,
            semilla=55,
            max_pasos=300,
            verbose=False,
        )
        res_c = entrenar(
            Coches(),
            cfg,
            generaciones=3,
            semilla=99,
            max_pasos=300,
            verbose=False,
        )

        max_a = [h["max"] for h in res_a["historial"]]
        max_b = [h["max"] for h in res_b["historial"]]
        max_c = [h["max"] for h in res_c["historial"]]

        self.assertEqual(max_a, max_b)
        self.assertNotEqual(max_a, max_c)


class TestAmbientesDetalle(unittest.TestCase):
    """Pruebas específicas de cohetes (M6), serpientes (L5) y naves (L7)."""

    def test_cohetes_aterrizaje_empuje_cero(self) -> None:
        """Con empuje 0 el cohete cae hasta tocar el suelo y marca aterrizado=True."""
        env = Cohetes()
        env.reset(seed=7)
        env.y = 5.0
        env.vy = -10.0

        for _ in range(120):
            if env.terminado():
                break
            env.paso((0.0, 0.0))

        self.assertTrue(env.aterrizado)
        tel = env.telemetria()
        self.assertIn("aterrizado", tel)
        self.assertTrue(tel["aterrizado"])

    def test_serpientes_sensor_peligro_cola(self) -> None:
        """La cola adyacente solo marca peligro si la manzana está sobre ella (L5)."""
        env = Serpientes()
        env.reset(seed=1)
        # Cabeza en (5, 5), cuello en (4, 5), cuerpo en (4, 6), cola en (5, 6)
        # (casilla 'abajo' de la cabeza -> índice 1 en VECTORES -> obs[7]).
        env.cuerpo = [(5, 5), (4, 5), (4, 6), (5, 6)]
        env.direccion = 3
        env.manzana = (0, 0)

        obs_sin_manzana_en_cola = env.observacion()
        self.assertEqual(float(obs_sin_manzana_en_cola[7]), 0.0)

        env.manzana = (5, 6)
        obs_con_manzana_en_cola = env.observacion()
        self.assertEqual(float(obs_con_manzana_en_cola[7]), 1.0)

    def test_naves_colision_exacta_en_borde(self) -> None:
        """Un meteorito que queda exactamente a RADIO_NAVE + RADIO_METEORITO mata la nave (L7)."""
        env = Naves()
        env.reset(seed=1)
        env.x = 0.0
        vel_caida, _, _ = env._parametros_oleada(env.DT)
        dy_caida = vel_caida * env.DT
        y_contacto = env.Y_NAVE + env.RADIO_NAVE + env.RADIO_METEORITO
        env.meteoritos = [(0.0, y_contacto + dy_caida, env.RADIO_METEORITO)]

        env.paso(1)  # quieta

        self.assertTrue(env.muerta)


if __name__ == "__main__":
    unittest.main()
