"""Regresiones de observación, estancamiento y carreras con tráfico v4."""

import numpy as np
import pytest

from neuro_engine.ambientes.coches import Coches, expandir_genoma_a_v4
from neuro_engine.carrera import Carrera
from neuro_engine.flota import Flota
from neuro_engine.pista import pista_por_defecto


def test_expansion_v4_conserva_trayectoria():
    """Compara byte por byte la trayectoria solitaria de v3 y v4."""
    v3 = Coches(trafico_en_obs=False, max_pasos=500)
    v4 = Coches(max_pasos=500)
    genoma = np.random.default_rng(7).normal(0, 0.1, 86)
    kwargs = dict(seed=42, registrar_trayectoria=True)
    r3 = v3.ejecutar_episodio(genoma, **kwargs)
    r4 = v4.ejecutar_episodio(expandir_genoma_a_v4(genoma), **kwargs)
    assert np.asarray(r3["trayectoria"]).tobytes() == np.asarray(r4["trayectoria"]).tobytes()
    assert r3["aptitud"] == r4["aptitud"]


def test_distancias_de_trafico():
    """Comprueba el cruce de meta, los rivales inactivos y el alcance."""
    coche = Coches()
    longitud = coche.pista.longitud_total
    coche.colocar_en(longitud - 5)
    coche.otros = [(5, 1, True), (longitud - 25, 1, True), (0, 1, False)]
    np.testing.assert_array_equal(coche.observacion()[11:], [10 / 60, 20 / 60])
    coche.otros = [(60, 1, True)]
    np.testing.assert_array_equal(coche.observacion()[11:], [1, 1])


@pytest.mark.parametrize("velocidad,activo,observar,esperado", [
    (1.0, True, True, 3),
    (0.5, True, True, 4),
    (1.0, False, True, 4),
    (1.0, True, False, 3),
])
def test_stall_con_trafico(velocidad, activo, observar, esperado):
    """Congela stall al seguir un rival activo en marcha, con o sin observación."""
    coche = Coches()
    coche.otros = [(5, velocidad, activo)]
    coche._pasos_sin_avance = 3
    if observar:
        coche.observacion()
        coche.otros = []
    coche.paso((0, 0))
    assert coche._pasos_sin_avance == esperado


@pytest.mark.parametrize("usar_flota", [False, True])
def test_fantasmas_y_adelantamiento(usar_flota):
    """Los fantasmas se ven y mejoran puestos sin registrar contacto."""
    carrera = Carrera(pista_por_defecto(), np.zeros((2, 98)),
                      usar_flota=usar_flota, colisiones=False)
    primero, segundo = carrera.coches
    segundo.colocar_en(1, 2.2)
    segundo.s_total = 1.0
    carrera.paso()
    assert carrera.observaciones[0][11] == 1 / 60
    assert carrera.adelantamientos == [0, 1]
    assert [c.n_choques for c in carrera.coches] == [0, 0]
    assert [c.dano for c in carrera.coches] == [0.0, 0.0]


def test_flota_v4_solitario():
    """Comprueba la observación y la salida con pesos de tráfico distintos de cero."""
    coche = Coches(n_salidas=2)
    genoma = np.random.default_rng(1).normal(0, 0.1, 98)
    observacion = coche.observacion()
    flota = Flota.desde_coches([coche], [genoma])
    flota.paso()
    np.testing.assert_array_equal(flota.obs_out[0, 11:], [1.0, 1.0])
    np.testing.assert_allclose(flota.obs_out[0], observacion, rtol=0, atol=1e-12)
    np.testing.assert_allclose(flota.salida_out[0], coche.red.forward(genoma, observacion),
                               rtol=0, atol=1e-12)
