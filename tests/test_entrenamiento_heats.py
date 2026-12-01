"""Pruebas del particionado, la evolución y el cambio de fase en heats."""

import hashlib

import numpy as np

from neuro_engine.ambientes.coches import expandir_poblacion_a_v5
from neuro_engine.entrenamiento_heats import (
    entrenar_heats,
    evaluar_poblacion_heats,
    sembrar_poblacion,
)
from neuro_engine.entrenar_heats import main
from neuro_engine.evolucion import ConfigEvolucion, cargar_checkpoint


def test_aptitud_determinista_en_heats():
    """La misma semilla y población generan las mismas aptitudes byte por byte."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (40, 98))
    args = dict(semilla_generacion=7, colisiones=True, max_pasos=12)
    a = evaluar_poblacion_heats(poblacion, **args)
    b = evaluar_poblacion_heats(poblacion, **args)
    assert a.shape == (40,)
    assert np.isfinite(a).all()
    assert a.tobytes() == b.tobytes()


def test_entrenar_y_cambiar_de_fase(tmp_path):
    """Corre una generación de fantasmas de 20 autos y reanuda con contactos vía CLI."""
    cfg = ConfigEvolucion(tam_poblacion=20)
    rng = np.random.default_rng(21)
    poblacion = rng.normal(0, 0.1, (20, 98))
    historial = entrenar_heats(
        poblacion, cfg, rng, fase=1, semilla=42, inicio_fase=0,
        generacion_inicial=0, generaciones=1, dir_salida=tmp_path, max_pasos=12,
    )
    assert len(historial) == 1
    base = tmp_path / "checkpoint-gen-001"
    nueva, g, _, meta = cargar_checkpoint(base)
    assert nueva.shape == poblacion.shape
    assert (g, meta["fase"], meta["colisiones"], meta["max_pasos"]) == (1, 1, False, 12)

    assert main([
        "--fase", "2", "--generaciones", "1", "--resume", str(base),
        "--salida", str(tmp_path),
    ]) == 0
    _, g, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-002")
    assert (g, meta["fase"], meta["colisiones"], meta["max_pasos"]) == (2, 2, True, 12)


def test_siembra_de_reoxlab(tmp_path):
    """Verifica la expansión de 100 semillas seguida por 100 mutantes reproducibles."""
    ruta = tmp_path / "genomas.npz"
    semillas = np.ones((100, 86))
    np.savez(ruta, genomas=semillas)
    a = sembrar_poblacion(ruta, np.random.default_rng(1))
    b = sembrar_poblacion(ruta, np.random.default_rng(1))
    assert a.shape == (200, 98)
    np.testing.assert_array_equal(a[:100, 66:78], np.zeros((100, 12)))
    assert np.any(a[100:, 66:78] != 0)
    assert a.tobytes() == b.tobytes()


def test_heats_tres_salidas_105():
    """Con n_salidas=3, una población de 105 se evalúa determinista."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (40, 105))
    args = dict(semilla_generacion=7, colisiones=True, max_pasos=12, n_salidas=3)
    a = evaluar_poblacion_heats(poblacion, **args)
    b = evaluar_poblacion_heats(poblacion, **args)
    assert a.shape == (40,)
    assert np.isfinite(a).all()
    assert a.tobytes() == b.tobytes()


def test_heats_tres_salidas_expande_desde_98_y_86():
    """Con n_salidas=3, 98 y 86 se expanden a 105 con el mismo resultado."""
    rng = np.random.default_rng(21)
    base = rng.normal(0, 0.1, (40, 98))
    args = dict(semilla_generacion=7, colisiones=True, max_pasos=12, n_salidas=3)
    desde_98 = evaluar_poblacion_heats(base, **args)
    desde_105 = evaluar_poblacion_heats(expandir_poblacion_a_v5(base), **args)
    assert desde_98.tobytes() == desde_105.tobytes()
    base86 = rng.normal(0, 0.1, (40, 86))
    a86 = evaluar_poblacion_heats(base86, **args)
    assert a86.shape == (40,) and np.isfinite(a86).all()


def test_heats_legacy_sin_cambios():
    """El camino de dos salidas da bit a bit lo mismo que antes de m6."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (40, 98))
    a = evaluar_poblacion_heats(
        poblacion, semilla_generacion=7, colisiones=True, max_pasos=12
    )
    assert hashlib.sha256(a.tobytes()).hexdigest() == (
        "cbf7f02d4c111e9d70371e90037a0afb7d4266cd49b03f40d6d9d43ca359b190"
    )


def test_heats_tres_salidas_rechaza_105_con_dos_salidas():
    """No hay camino 105 -> 98: una población de 105 con 2 salidas se rechaza."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (40, 105))
    try:
        evaluar_poblacion_heats(
            poblacion, semilla_generacion=7, colisiones=True, max_pasos=12
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Se esperaba ValueError para 105 genomas con 2 salidas.")


def test_heats_tres_salidas_rechaza_ancho_erroneo():
    """Con n_salidas=3, un ancho que no es 68/80/86/98/105 se rechaza."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (40, 100))
    try:
        evaluar_poblacion_heats(
            poblacion, semilla_generacion=7, colisiones=True, max_pasos=12,
            n_salidas=3,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Se esperaba ValueError para 100 genomas con 3 salidas.")


def test_entrenar_heats_tres_salidas(tmp_path):
    """Una fase con 3 salidas guarda genomas de 105 y n_salidas=3 en el meta."""
    cfg = ConfigEvolucion(tam_poblacion=20)
    rng = np.random.default_rng(21)
    poblacion = rng.normal(0, 0.1, (20, 98))
    historial = entrenar_heats(
        poblacion, cfg, rng, fase=1, semilla=42, inicio_fase=0,
        generacion_inicial=0, generaciones=1, dir_salida=tmp_path, max_pasos=12,
        n_salidas=3,
    )
    assert len(historial) == 1
    nueva, g, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-001")
    assert nueva.shape == (20, 105)
    assert meta["n_salidas"] == 3


def test_siembra_tres_salidas(tmp_path):
    """Sembrar con 3 salidas da 200 genomas de 105 con el freno en sesgo −6."""
    ruta = tmp_path / "genomas.npz"
    np.savez(ruta, genomas=np.ones((100, 86)))
    a = sembrar_poblacion(ruta, np.random.default_rng(1), n_salidas=3)
    b = sembrar_poblacion(ruta, np.random.default_rng(1), n_salidas=3)
    assert a.shape == (200, 105)
    np.testing.assert_array_equal(a[:100, -1], np.full(100, -6.0))
    assert a.tobytes() == b.tobytes()


def test_cli_heats_tres_salidas_y_resume(tmp_path):
    """El CLI con --n-salidas 3 siembra y entrena en 105; el resume lo conserva."""
    ruta = tmp_path / "genomas.npz"
    np.savez(ruta, genomas=np.ones((100, 86)))
    assert main([
        "--fase", "1", "--generaciones", "1", "--semillas", str(ruta),
        "--salida", str(tmp_path), "--n-salidas", "3",
    ]) == 0
    nueva, g, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-001")
    assert nueva.shape == (200, 105)
    assert meta["n_salidas"] == 3
    # Reanudar la fase 2 pidiendo 2 salidas se rechaza: se conserva el checkpoint.
    try:
        main([
            "--fase", "2", "--generaciones", "1",
            "--resume", str(tmp_path / "checkpoint-gen-001"),
            "--salida", str(tmp_path), "--n-salidas", "2",
        ])
    except SystemExit:
        pass
    else:
        raise AssertionError("Se esperaba SystemExit al cambiar n_salidas en resume.")


def test_progreso_heat_informa_cada_heat():
    """progreso_heat se llama tras cada heat con su número, el total y el tiempo."""
    poblacion = np.random.default_rng(21).normal(0, 0.1, (10, 98))
    avisos = []

    def progreso(numero, total, segundos):
        """Registra cada aviso de heat completado."""
        avisos.append((numero, total, segundos))

    evaluar_poblacion_heats(
        poblacion, semilla_generacion=7, colisiones=True, max_pasos=12,
        tam_heat=5, progreso_heat=progreso)
    assert [a[0] for a in avisos] == [1, 2]
    assert all(a[1] == 2 for a in avisos)
    assert all(a[2] >= 0.0 for a in avisos)


def test_heats_tres_salidas_n_oculta_4():
    """Con n_oculta=4 y n_salidas=3, una población de 71 se evalúa determinista.

    Hallazgo 3 de Hydrogen: el camino de 3 salidas con ancho oculto distinto
    de 6 no tenía caso explícito (71 parámetros, sin expansión).
    """
    poblacion = np.random.default_rng(21).normal(0, 0.1, (10, 71))
    args = dict(semilla_generacion=7, colisiones=True, max_pasos=12,
                n_oculta=4, n_salidas=3)
    a = evaluar_poblacion_heats(poblacion, **args)
    b = evaluar_poblacion_heats(poblacion, **args)
    assert a.shape == (10,)
    assert np.isfinite(a).all()
    assert a.tobytes() == b.tobytes()
    # El ancho de 2 salidas (66) se rechaza con 3 salidas.
    try:
        evaluar_poblacion_heats(
            np.random.default_rng(21).normal(0, 0.1, (10, 66)), **args
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Se esperaba ValueError para 66 genomas con 3 salidas.")
