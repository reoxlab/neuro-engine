"""Pruebas del CLI de entrenamiento: --pista y su combinación con --resume."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuro_engine import entrenar as mod_entrenar
from neuro_engine.ambientes.coches import Coches
from neuro_engine.entrenar import main, resolver_pista
from neuro_engine.pista import Pista, pista_por_defecto


def _circulo_csv(ruta: Path, radio: float = 50.0, n: int = 16) -> None:
    """Escribe un CSV x,y con n puntos sobre un círculo de radio dado."""
    filas = ["x,y"]
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        filas.append(f"{radio * math.cos(ang):.6f},{radio * math.sin(ang):.6f}")
    ruta.write_text("\n".join(filas) + "\n", encoding="utf-8")


class TestResolverPista(unittest.TestCase):
    """Verifica la resolución de cada valor admitido por --pista."""

    def test_defecto_devuelve_none(self) -> None:
        """None y 'defecto' dejan que el ambiente use su pista por defecto."""
        self.assertIsNone(resolver_pista(None))
        self.assertIsNone(resolver_pista("defecto"))

    def test_ruta_json_carga_la_pista(self) -> None:
        """Una ruta .json se carga con Pista.cargar_json."""
        pista = pista_por_defecto()
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "pista.json"
            pista.guardar_json(ruta)
            cargada = resolver_pista(str(ruta))
            self.assertIsInstance(cargada, Pista)
            self.assertAlmostEqual(
                cargada.longitud_total, pista.longitud_total, places=6
            )
            self.assertEqual(cargada.semiancho, pista.semiancho)

    def test_ruta_csv_carga_la_pista(self) -> None:
        """Una ruta .csv se carga con Pista.cargar_csv."""
        n = 16
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "pista.csv"
            _circulo_csv(ruta, n=n)
            cargada = resolver_pista(str(ruta))
            self.assertIsInstance(cargada, Pista)
            esperado = 2.0 * n * 50.0 * math.sin(math.pi / n)
            self.assertAlmostEqual(cargada.longitud_total, esperado, delta=0.5)

    def test_ruta_inexistente_da_error_claro(self) -> None:
        """Una ruta que no existe produce ValueError con el motivo."""
        with self.assertRaises(ValueError) as ctx:
            resolver_pista("/no/existe/pista.json")
        self.assertIn("no existe", str(ctx.exception))

    def test_extension_no_soportada_da_error_claro(self) -> None:
        """Una extensión distinta de .json/.csv produce ValueError."""
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "pista.txt"
            ruta.write_text("x,y\n0,0\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                resolver_pista(str(ruta))
            self.assertIn("no soportada", str(ctx.exception))

    def test_monaco(self) -> None:
        """'monaco' usa pista_monaco() si existe, o falla con mensaje claro."""
        try:
            from neuro_engine.pista import pista_monaco  # noqa: F401
        except ImportError:
            with self.assertRaises(ValueError) as ctx:
                resolver_pista("monaco")
            self.assertIn("aún no está disponible", str(ctx.exception))
        else:
            pista = resolver_pista("monaco")
            self.assertIsInstance(pista, Pista)
            self.assertGreater(pista.longitud_total, 0.0)


class TestCliPista(unittest.TestCase):
    """Verifica que --pista llega al ambiente y combina con --resume."""

    def test_pista_json_llega_al_ambiente(self) -> None:
        """El ambiente Coches se construye con la pista del JSON indicado."""
        capturado: dict = {}

        class CochesEspia(Coches):
            def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                capturado.update(kwargs)
                super().__init__(*args, **kwargs)

        pista = pista_por_defecto()
        with tempfile.TemporaryDirectory() as tmp:
            ruta_pista = Path(tmp) / "pista.json"
            pista.guardar_json(ruta_pista)
            salida = Path(tmp) / "run"
            anterior = mod_entrenar.AMBIENTES["coches"]
            mod_entrenar.AMBIENTES["coches"] = CochesEspia
            try:
                rc = main(
                    [
                        "--ambiente", "coches",
                        "--poblacion", "20",
                        "--generaciones", "2",
                        "--semilla", "7",
                        "--max-pasos", "50",
                        "--pista", str(ruta_pista),
                        "--salida", str(salida),
                    ]
                )
            finally:
                mod_entrenar.AMBIENTES["coches"] = anterior
            self.assertEqual(rc, 0)
            self.assertIn("pista", capturado)
            self.assertIsInstance(capturado["pista"], Pista)
            self.assertAlmostEqual(
                capturado["pista"].longitud_total,
                pista.longitud_total,
                places=6,
            )
            log = json.loads((salida / "log.json").read_text(encoding="utf-8"))
            self.assertEqual(len(log["historial"]), 2)

    def test_pista_monaco_ausente_falla_en_cli(self) -> None:
        """Sin pista_monaco, --pista monaco aborta con error (código 2)."""
        try:
            from neuro_engine.pista import pista_monaco  # noqa: F401
        except ImportError:
            with self.assertRaises(SystemExit) as ctx:
                main(["--ambiente", "coches", "--pista", "monaco"])
            self.assertEqual(ctx.exception.code, 2)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                rc = main(
                    [
                        "--ambiente", "coches",
                        "--poblacion", "20",
                        "--generaciones", "1",
                        "--semilla", "7",
                        "--max-pasos", "50",
                        "--pista", "monaco",
                        "--salida", str(Path(tmp) / "run"),
                    ]
                )
                self.assertEqual(rc, 0)

    def test_resume_con_pista(self) -> None:
        """--resume + --pista continúa la población en la pista indicada."""
        pista = pista_por_defecto()
        with tempfile.TemporaryDirectory() as tmp:
            ruta_pista = Path(tmp) / "pista.json"
            pista.guardar_json(ruta_pista)
            salida = Path(tmp) / "run"
            base = [
                "--ambiente", "coches",
                "--poblacion", "20",
                "--semilla", "7",
                "--max-pasos", "50",
                "--pista", str(ruta_pista),
                "--salida", str(salida),
            ]
            rc = main(base + ["--generaciones", "2", "--checkpoint-cada", "1"])
            self.assertEqual(rc, 0)
            self.assertTrue((salida / "checkpoint-gen-002.json").exists())
            rc = main(
                base
                + ["--generaciones", "3", "--resume", str(salida / "checkpoint-gen-002")]
            )
            self.assertEqual(rc, 0)
            log = json.loads((salida / "log.json").read_text(encoding="utf-8"))
            # El historial nuevo contiene solo la generación reanudada (gen 2).
            self.assertEqual(len(log["historial"]), 1)
            self.assertEqual(log["historial"][0]["generacion"], 2)


if __name__ == "__main__":
    unittest.main()
