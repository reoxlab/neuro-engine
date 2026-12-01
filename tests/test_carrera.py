"""Pruebas de los tiempos por vuelta y los gaps de Carrera."""

import numpy as np
import pytest

from neuro_engine.ambientes.coches import Coches, N_PARAMETROS_V4
from neuro_engine.carrera import Carrera
from neuro_engine.pista import pista_por_defecto


def test_usar_flota_exige_misma_estrategia_pits():
    """Comprueba que pits_por_auto distinto por auto fuerza el camino escalar.

    La flota toma los parámetros de pits de una sola plantilla: con dos
    caudales distintos usa escalar; con la misma estrategia, flota.
    """
    pista = pista_por_defecto()
    genomas = np.zeros((2, N_PARAMETROS_V4))
    misma = Carrera(pista, genomas, usar_flota=True,
                  pits_por_auto=[{"pit_caudal": 40.0}, {"pit_caudal": 40.0}])
    assert misma.usar_flota
    distinta = Carrera(pista, genomas, usar_flota=True,
                     pits_por_auto=[{"pit_caudal": 40.0}, {"pit_caudal": 30.0}])
    assert not distinta.usar_flota


def test_gaps_por_indice_de_parrilla():
    """Comprueba los gaps de dos autos con el líder fuera del índice cero."""
    carrera = Carrera(pista_por_defecto(), np.zeros((2, N_PARAMETROS_V4)))
    rezagado, lider = carrera.coches
    rezagado.s_total, lider.s_total = 100.0, 130.0
    rezagado.v = 10.0
    assert carrera.gaps() == [(3.0, 3.0), (None, None)]

    rezagado.v = 0.0
    assert carrera.gaps() == [(15.0, 15.0), (None, None)]


@pytest.mark.parametrize("usar_flota", [False, True])
def test_tiempos_de_dos_vueltas(usar_flota):
    """Simula dos cruces de meta y verifica duraciones en ambas rutas de paso."""
    pista = pista_por_defecto()
    carrera = Carrera(pista, np.zeros((1, N_PARAMETROS_V4)), usar_flota=usar_flota)
    coche = carrera.coches[0]
    assert carrera.ultima_vuelta(0) is None
    assert carrera.mejor_vuelta(0) is None
    assert carrera.mejor_vuelta_carrera() is None

    cruces = []
    for pasos_previos in (8, 20):
        for _ in range(pasos_previos):
            carrera.paso()
        coche.colocar_en(pista.longitud_total - 0.1, 0.0)
        coche.s_total = pista.longitud_total
        coche.v = 24.0
        # Fuerza la sincronización completa después de recolocar el coche.
        carrera._flota = None
        vueltas_previas = coche.vueltas
        for _ in range(10):
            carrera.paso()
            if coche.vueltas > vueltas_previas:
                cruces.append(carrera.paso_num)
                break

    assert len(cruces) == coche.vueltas == 2
    primera = cruces[0] * Coches.DT
    segunda = (cruces[1] - cruces[0]) * Coches.DT
    assert carrera.tiempos_vuelta == [[primera, segunda]]
    assert carrera.ultima_vuelta(0) == segunda
    assert carrera.mejor_vuelta(0) == primera
    assert carrera.mejor_vuelta_carrera() == (primera, 0)
