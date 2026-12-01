"""Pruebas unitarias para el algoritmo evolutivo (neuro_engine.evolucion)."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from neuro_engine.ambientes.voladores import Voladores
from neuro_engine.entrenar import entrenar, main
from neuro_engine.evolucion import (
    ConfigEvolucion,
    cargar_checkpoint,
    guardar_checkpoint,
    mutar,
    seleccionar_padre,
    sigma_en,
    siguiente_generacion,
)


class TestSigma(unittest.TestCase):
    """Verifica el esquema de decaimiento de sigma por generación."""

    def test_sigma_lineal_extremos_y_monotonicidad(self) -> None:
        """Comprueba los extremos y el decrecimiento monótono en 27 generaciones."""
        cfg = ConfigEvolucion(
            sigma_ini=0.25,
            sigma_fin=0.05,
            decaimiento="lineal",
        )
        self.assertAlmostEqual(sigma_en(0, 27, cfg), 0.25, places=9)
        self.assertAlmostEqual(sigma_en(26, 27, cfg), 0.05, places=9)

        valores = [sigma_en(g, 27, cfg) for g in range(27)]
        for g in range(26):
            self.assertGreaterEqual(valores[g], valores[g + 1])

    def test_decaimiento_invalido_lanza_error(self) -> None:
        """Un tipo de decaimiento no soportado debe lanzar ValueError en sigma_en."""
        cfg = ConfigEvolucion(decaimiento="lineal")
        cfg.decaimiento = "cuadratico"
        with self.assertRaises(ValueError):
            sigma_en(0, 10, cfg)


class TestConfigEvolucionValidacion(unittest.TestCase):
    """Verifica las validaciones de ConfigEvolucion.__post_init__ (L11)."""

    def test_valores_invalidos_lanzan_value_error(self) -> None:
        """torneo_k < 1, decaimiento inválido y sigma_ini < sigma_fin lanzan ValueError."""
        with self.assertRaises(ValueError):
            ConfigEvolucion(torneo_k=0)
        with self.assertRaises(ValueError):
            ConfigEvolucion(torneo_k=-2)
        with self.assertRaises(ValueError):
            ConfigEvolucion(decaimiento="cuadratico")
        with self.assertRaises(ValueError):
            ConfigEvolucion(sigma_ini=0.05, sigma_fin=0.25)


class TestElitismo(unittest.TestCase):
    """Verifica que siguiente_generacion preserva élites y forma."""

    def test_preserva_dos_mejores_elites_y_forma(self) -> None:
        """Las dos primeras filas deben ser exactamente los genomas 9 y 8."""
        n_param = 6
        poblacion = np.array(
            [np.full(n_param, float(i), dtype=np.float64) for i in range(10)],
            dtype=np.float64,
        )
        aptitudes = np.arange(10, dtype=np.float64)
        cfg = ConfigEvolucion(
            tam_poblacion=10,
            n_elites=2,
            n_exploradores=1,
            torneo_k=2,
        )
        rng = np.random.default_rng(77)

        nueva = siguiente_generacion(poblacion, aptitudes, rng, cfg, 0, 10)

        self.assertEqual(nueva.shape, (10, n_param))
        self.assertTrue(np.array_equal(nueva[0], poblacion[9]))
        self.assertTrue(np.array_equal(nueva[1], poblacion[8]))


class TestTorneo(unittest.TestCase):
    """Verifica la selección por torneo de padres."""

    def test_seleccionar_padre_devuelve_individuo_de_la_poblacion(self) -> None:
        """El padre elegido debe coincidir exactamente con alguna fila."""
        poblacion = np.arange(40, dtype=np.float64).reshape(8, 5)
        aptitudes = np.array([1.0, 5.0, 2.0, 9.0, 0.0, 4.0, 3.0, 7.0])
        rng = np.random.default_rng(99)

        padre = seleccionar_padre(poblacion, aptitudes, rng, torneo_k=3)
        self.assertTrue(any(np.array_equal(padre, fila) for fila in poblacion))

    def test_seleccionar_padre_torneo_k_uno(self) -> None:
        """Con torneo_k=1 también devuelve un genoma válido de la población."""
        poblacion = np.arange(30, dtype=np.float64).reshape(6, 5)
        aptitudes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        rng = np.random.default_rng(101)

        padre = seleccionar_padre(poblacion, aptitudes, rng, torneo_k=1)
        self.assertTrue(any(np.array_equal(padre, fila) for fila in poblacion))


class TestMutar(unittest.TestCase):
    """Verifica el operador de mutación gaussiana por gen."""

    def test_mutar_probabilidad_cero_devuelve_copia_identica(self) -> None:
        """Con p_mut=0.0 no cambia ningún gen y retorna una copia separada."""
        original = np.linspace(-1.0, 1.0, 50, dtype=np.float64)
        respaldo = original.copy()
        rng = np.random.default_rng(11)

        mutado = mutar(original, rng, p_mut=0.0, sigma=0.5)

        self.assertTrue(np.array_equal(mutado, original))
        self.assertTrue(np.array_equal(original, respaldo))
        self.assertIsNot(mutado, original)

    def test_mutar_probabilidad_uno_cambia_genes_sin_alterar_original(self) -> None:
        """Con p_mut=1.0 y sigma>0 difieren al menos 90% de genes sin mutar el original."""
        original = np.zeros(200, dtype=np.float64)
        respaldo = original.copy()
        rng = np.random.default_rng(22)

        mutado = mutar(original, rng, p_mut=1.0, sigma=0.25)

        fraccion_distintos = float(np.mean(mutado != original))
        self.assertGreaterEqual(fraccion_distintos, 0.9)
        self.assertTrue(np.array_equal(original, respaldo))


class TestCheckpoint(unittest.TestCase):
    """Verifica el guardado y restauración exacta de checkpoints."""

    def test_guardar_y_cargar_checkpoint(self) -> None:
        """Restaura población, generación y secuencia futura del RNG."""
        rng = np.random.default_rng(2025)
        poblacion = rng.normal(0.0, 1.0, size=(12, 15))
        generacion = 7

        with tempfile.TemporaryDirectory() as tmp_dir:
            ruta_base = Path(tmp_dir) / "ckpt-test"
            guardar_checkpoint(
                ruta_base,
                poblacion,
                generacion,
                rng,
                meta={"ambiente": "coches", "semilla": 2025},
            )

            # Genera 5 números con el RNG original DESPUÉS de guardar.
            seq_original = rng.random(5)

            pob_cargada, gen_cargada, rng_cargado, meta = cargar_checkpoint(
                ruta_base
            )
            seq_cargada = rng_cargado.random(5)

        self.assertTrue(np.array_equal(pob_cargada, poblacion))
        self.assertEqual(gen_cargada, generacion)
        self.assertTrue(np.array_equal(seq_original, seq_cargada))
        self.assertEqual(meta["ambiente"], "coches")

    def test_checkpoint_roundtrip_config_evolucion(self) -> None:
        """guardar_checkpoint guarda y restaura config_evolucion, total y max_pasos."""
        rng = np.random.default_rng(314)
        poblacion = rng.normal(0.0, 1.0, size=(16, 10))
        cfg = ConfigEvolucion(
            tam_poblacion=16,
            n_elites=3,
            torneo_k=5,
            p_mut=0.45,
            sigma_ini=0.4,
            sigma_fin=0.1,
            decaimiento="exponencial",
            n_exploradores=2,
            sigma_explorador=0.6,
            escala_ini=0.8,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            ruta_base = Path(tmp_dir) / "ckpt-cfg"
            guardar_checkpoint(
                ruta_base,
                poblacion,
                4,
                rng,
                meta={"ambiente": "coches", "semilla": 314},
                config=cfg,
                total_generaciones=20,
                max_pasos=900,
            )
            _, gen_cargada, _, meta = cargar_checkpoint(ruta_base)

        self.assertEqual(gen_cargada, 4)
        self.assertEqual(meta["config_evolucion"], asdict(cfg))
        self.assertEqual(meta["total_generaciones"], 20)
        self.assertEqual(meta["max_pasos"], 900)

    def test_resume_extremo_a_extremo_cli_restaura_configuracion(self) -> None:
        """Corrida B reanudada con flags conflictivos coincide con corrida C ininterrumpida."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            dir_a = base / "corrida_a"
            dir_b = base / "corrida_b"
            dir_c = base / "corrida_c"

            # Corrida A: 3 generaciones con checkpoint en la 3 (sigma constante
            # para que la extensión 3 -> 5 preserve exactamente el plan de sigma).
            args_comunes = [
                "--ambiente", "coches",
                "--poblacion", "10",
                "--semilla", "42",
                "--max-pasos", "80",
                "--p-mut", "0.35",
                "--sigma-ini", "0.2",
                "--sigma-fin", "0.2",
                "--elites", "2",
                "--torneo", "2",
            ]
            with redirect_stdout(io.StringIO()):
                rc_a = main(
                    args_comunes
                    + ["--generaciones", "3", "--checkpoint-cada", "3", "--salida", str(dir_a)]
                )
            self.assertEqual(rc_a, 0)

            ckpt = dir_a / "checkpoint-gen-003"
            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                rc_b = main(
                    [
                        "--resume", str(ckpt),
                        "--generaciones", "5",
                        "--p-mut", "0.9",
                        "--sigma-ini", "0.9",
                        "--salida", str(dir_b),
                    ]
                )
            self.assertEqual(rc_b, 0)
            salida_b = buf_b.getvalue()
            self.assertIn("--p-mut", salida_b)
            self.assertIn("--sigma-ini", salida_b)

            with redirect_stdout(io.StringIO()):
                rc_c = main(
                    args_comunes + ["--generaciones", "5", "--salida", str(dir_c)]
                )
            self.assertEqual(rc_c, 0)

            log_b = json.loads((dir_b / "log.json").read_text(encoding="utf-8"))
            log_c = json.loads((dir_c / "log.json").read_text(encoding="utf-8"))

            max_b = [h["max"] for h in log_b["historial"]]
            max_c_34 = [h["max"] for h in log_c["historial"][3:5]]
            self.assertEqual(len(max_b), 2)
            self.assertEqual(max_b, max_c_34)

    def test_resume_intermedio_con_sigma_decreciente_ignora_generaciones_menor(self) -> None:
        """Reanudar un checkpoint intermedio restaura sigma decreciente y total guardado."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            dir_c = base / "corrida_c"
            dir_b = base / "corrida_b"

            with redirect_stdout(io.StringIO()):
                rc_c = main(
                    [
                        "--ambiente", "coches",
                        "--poblacion", "10",
                        "--generaciones", "5",
                        "--semilla", "77",
                        "--max-pasos", "80",
                        "--p-mut", "0.35",
                        "--sigma-ini", "0.25",
                        "--sigma-fin", "0.05",
                        "--elites", "2",
                        "--torneo", "2",
                        "--checkpoint-cada", "3",
                        "--salida", str(dir_c),
                    ]
                )
            self.assertEqual(rc_c, 0)

            ckpt = dir_c / "checkpoint-gen-003"
            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                rc_b = main(
                    [
                        "--resume", str(ckpt),
                        "--generaciones", "2",
                        "--p-mut", "0.9",
                        "--sigma-ini", "0.9",
                        "--salida", str(dir_b),
                    ]
                )
            self.assertEqual(rc_b, 0)
            self.assertIn("--generaciones", buf_b.getvalue())

            log_b = json.loads((dir_b / "log.json").read_text(encoding="utf-8"))
            log_c = json.loads((dir_c / "log.json").read_text(encoding="utf-8"))

            self.assertEqual(
                [h["max"] for h in log_b["historial"]],
                [h["max"] for h in log_c["historial"][3:5]],
            )


class TestPoblacionGrande(unittest.TestCase):
    """Verifica entrenamiento con población > 1000 sin colisión de seed_ep (L9)."""

    def test_entrenar_poblacion_1005(self) -> None:
        """entrenar() con tam_poblacion=1005, 2 gens y max_pasos=10 termina sin error."""
        cfg = ConfigEvolucion(
            tam_poblacion=1005,
            n_elites=4,
            n_exploradores=2,
            torneo_k=4,
        )
        resultado = entrenar(
            Voladores(max_pasos=10),
            cfg,
            generaciones=2,
            semilla=13,
            max_pasos=10,
            verbose=False,
        )
        self.assertEqual(len(resultado["historial"]), 2)


if __name__ == "__main__":
    unittest.main()
