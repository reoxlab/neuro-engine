"""Contratos de configuración, aptitud de heats y servicio del muro."""

from dataclasses import fields, replace

import numpy as np
import pytest

from neuro_engine.ambientes.coches import Coches
from neuro_engine.entrenamiento_heats import evaluar_poblacion_heats
from neuro_engine.entrenar import entrenar
from neuro_engine.hiperparametros import (
    Hiperparametros,
    HiperparametrosEngine,
    HiperparametrosPits,
    HiperparametrosSesion,
    REGLAMENTO,
    parametros_engine,
    presupuesto_pits,
    validar_tope,
)


@pytest.mark.parametrize(
    "tipo,campo",
    [pytest.param(tipo, campo, id=campo.name)
     for tipo in (HiperparametrosEngine, HiperparametrosPits, HiperparametrosSesion)
     for campo in fields(tipo) if "ui" in campo.metadata],
)
def test_rango_por_campo(tipo, campo):
    """Comprueba ambos extremos inválidos de cada intervalo o categoría del tipo."""
    dominio = campo.metadata["ui"]
    invalidos = ("fuera del dominio",) if campo.metadata["opciones"] else (dominio[0] - 1, dominio[1] + 1)
    for valor in invalidos:
        with pytest.raises(ValueError, match=campo.name):
            tipo(**{campo.name: valor})


def test_relaciones_y_serializacion():
    """Comprueba las invariantes entre campos y la reconstrucción desde JSON."""
    with pytest.raises(ValueError, match="sigma_fin"):
        HiperparametrosEngine(sigma_ini=0.05, sigma_fin=0.06)
    with pytest.raises(ValueError, match="descendientes"):
        HiperparametrosEngine(tam_poblacion=8, n_elites=8)
    with pytest.raises(ValueError, match="pista"):
        HiperparametrosSesion(pista="")
    config = Hiperparametros(
        engine=HiperparametrosEngine(n_oculta=4), pits=HiperparametrosPits(cambio_ruedas=False),
    )
    assert Hiperparametros.desde_dict(config.a_dict()) == config
    coche = Coches(**config.a_kwargs_coches())
    assert coche.capas == [13, 4, 3]
    assert not coche.cambio_ruedas
    assert config.a_config_evolucion().tam_poblacion == config.engine.tam_poblacion


def test_tope_combinado():
    """Comprueba los repartos de 98 parámetros y el rechazo de excesos."""
    # Con 2 salidas (legacy, entrenamiento y juego): 66/82/98.
    for h, motor, muro in ((4, 66, 32), (5, 82, 16), (6, 98, 0)):
        assert parametros_engine(h) == motor
        assert presupuesto_pits(h) == muro
        validar_tope(h, muro)
        with pytest.raises(ValueError, match="98"):
            validar_tope(h, muro + 1)
    with pytest.raises(ValueError, match="98"):
        validar_tope(7)
    # Con 3 salidas (motor por defecto): 71/88/105; con h=6 el motor solo
    # ya supera el tope 98 (M2), así que no pasa la validación.
    for h, motor, muro in ((4, 71, 27), (5, 88, 10), (6, 105, -7)):
        assert parametros_engine(h, 3) == motor
        assert presupuesto_pits(h, 3) == muro
    validar_tope(4, 27, 3)
    validar_tope(5, 10, 3)
    with pytest.raises(ValueError, match="98"):
        validar_tope(6, 0, 3)
    # Con menos entradas el motor cuesta menos (m-rev1): legacy (8) con
    # h=6 son 68 parámetros, y con h=5 y muro de 25 caben (57 + 25 = 82).
    assert parametros_engine(6, 2, 8) == 68
    assert parametros_engine(6, 3, 11) == 93
    validar_tope(5, 25, 2, 8)


def test_determinismo_dos_generaciones():
    """Verifica tamaños y determinismo del heat histórico. Devuelve None."""
    config = Hiperparametros(engine=HiperparametrosEngine(tam_poblacion=8, n_oculta=5))
    corridas = [
        entrenar(Coches(), config.a_config_evolucion(), generaciones=2, semilla=42,
                 max_pasos=60, n_oculta=5, pits=config.a_dict()["pits"], tam_heat=5,
                 verbose=False)
        for _ in range(2)
    ]
    assert all(len(res["mejor_genoma"]) == 82 for res in corridas)
    for clave in ("mejor_aptitud", "mejor_genoma"):
        assert np.asarray(corridas[0][clave]).tobytes() == np.asarray(corridas[1][clave]).tobytes()
    assert corridas[0]["historial"] == corridas[1]["historial"]


def test_coef_c_solo_ganador(monkeypatch):
    """Simula un empate por el liderato y comprueba el desempate por índice original."""

    class Heat:
        """Carrera sin pasos con dos líderes y una parrilla permutada."""

        def __init__(self, pista, genomas, **kwargs):
            """Usa la primera columna de genomas como progreso. Pista y kwargs se omiten."""
            self.coches = [type("Auto", (), {"s_total": g[0], "vueltas": 0, "n_choques": 0})
                           for g in genomas]
            self.adelantamientos = [0] * len(self.coches)

        def terminada(self):
            """Devuelve True porque el fixture contiene el resultado final."""
            return True

    monkeypatch.setattr("neuro_engine.entrenamiento_heats.Carrera", Heat)
    poblacion = np.zeros((3, 98))
    poblacion[:, 0] = (100.0, 100.0, 80.0)
    kwargs = {"semilla_generacion": 42, "colisiones": True}
    anterior = evaluar_poblacion_heats(poblacion, **kwargs)
    premiada = evaluar_poblacion_heats(poblacion, coef_c=32.0, **kwargs)
    np.testing.assert_array_equal(premiada - anterior, [32.0, 0.0, 0.0])


def test_parada_solo_para_repostar(monkeypatch):
    """Comprueba la carga a 60 kg, sin restaurar desgaste ni daño."""
    pits = replace(HiperparametrosPits(), gas_objetivo_frac=0.5, cambio_ruedas=False,
                   reparar_en_parada=False)
    coche = Coches(**Hiperparametros(pits=pits).a_kwargs_coches())
    coche.reset(seed=42)
    coche.combustible = 48.0
    coche.desgaste = 0.45
    coche.dano = 0.25
    def pedir_parada():
        """Devuelve True para forzar la orden del muro con el auto detenido."""
        return True

    monkeypatch.setattr(coche, "decidir_pits", pedir_parada)
    orden = coche.decidir_muro({})
    assert orden["gas_objetivo_kg"] == 60.0
    assert orden["cambio_ruedas"] is False
    assert orden["tiempo_reparacion_s"] == 0.0
    assert coche.iniciar_parada() == 0.3
    for _ in range(18):
        assert coche.en_parada
        coche._paso_parada()
    assert not coche.en_parada
    assert coche.paradas_pits == 1
    assert coche.combustible == pytest.approx(60.0)
    assert coche.desgaste == 0.45
    assert coche.dano == 0.25
    assert coche.iniciar_parada() == 0.0
    assert not coche.en_parada


def test_parametros_servicio_pits():
    """Comprueba el catálogo y la transmisión de los tres ajustes al auto."""
    ajustes = {"pit_caudal": 35.0, "pit_tiempo_llantas": 3.0, "k_rep": 0.0}
    # 34 tras sacar los 3 de servicio, menos k_comp y mu_compuesto, que
    # la tabla COMPUESTOS sustituye como fuente única del compuesto.
    assert len(REGLAMENTO) == 32
    assert REGLAMENTO.keys().isdisjoint(ajustes)
    pits = HiperparametrosPits(**ajustes)
    coche = Coches(**Hiperparametros(pits=pits).a_kwargs_coches())
    for nombre, valor in ajustes.items():
        assert getattr(coche, nombre) == valor
    coche.dano = 0.5
    assert coche.iniciar_parada() == 3.0
    assert coche.dano == 0.0


@pytest.mark.parametrize("valor", (True, 60.0, "60"))
def test_max_pasos_rechaza_otros_tipos(valor):
    """Comprueba que max_pasos rechaza valor si el tipo no es int ni None."""
    with pytest.raises(ValueError, match="max_pasos"):
        HiperparametrosSesion(max_pasos=valor)


@pytest.mark.parametrize("muro", ("v1", "v3"))
@pytest.mark.parametrize("campo,valor", (
    ("gas_objetivo_frac", 0.4),
    ("cambio_ruedas", 1),
    ("reparar_en_parada", 0),
    ("pit_caudal", "40"),
    ("pit_tiempo_llantas", 0),
    ("k_rep", -1),
    ("compuesto_inicial", "lluvia"),
    ("plan_compuestos", ("medio", "lluvia")),
    ("pit_umbral_desgaste", -0.1),
    ("pit_consumo_vuelta", -5),
    ("pit_margen_combustible", -1),
    ("d_umbral_parada", 1.5),
    ("pit_ventana_decision", -10),
))
def test_coches_valida_ajustes_directos_de_pits(muro, campo, valor):
    """Comprueba que el constructor rechaza el valor de campo para ambos muros."""
    with pytest.raises(ValueError):
        Coches(muro=muro, n_oculta=4, **{campo: valor})
