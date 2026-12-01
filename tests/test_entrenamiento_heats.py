"""Pruebas del particionado, la evolución y el cambio de fase en heats."""

import numpy as np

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
