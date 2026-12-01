"""Pruebas de la tabla aprobada y del ciclo de llantas en boxes."""

import json

import pytest

from neuro_engine.ambientes.coches import Coches
from neuro_engine.hiperparametros import COMPUESTOS, Hiperparametros, HiperparametrosPits


@pytest.mark.parametrize(
    "nombre,mu,desgaste", [("blando", 1.10, 1.8), ("medio", 1.00, 1.0), ("duro", 0.92, 0.6)],
)
def test_tabla_y_agarre(nombre, mu, desgaste):
    """Verifica los coeficientes aprobados, el agarre efectivo y la telemetría."""
    assert COMPUESTOS[nombre] == {"mu": mu, "desgaste": desgaste}
    coche = Coches(compuesto=nombre)
    assert coche.k_comp == desgaste
    coche.desgaste = 0.6
    assert coche.mu_efectivo() == pytest.approx(mu * 0.8)
    for estado in (coche.estado_muro(), coche.estado_pits(), coche.telemetria()):
        assert estado["compuesto"] == nombre


def test_llantas_duracion_cero_monta_compuesto():
    """Comprueba que una parada sin pasos de llantas aplica el plan.

    Con pit_tiempo_llantas mutado a 0 tras construir, iniciar_parada
    monta el primer compuesto del plan (duro) y restablece el desgaste.
    """
    coche = Coches(compuesto_inicial="medio", plan_compuestos=("duro",))
    coche.pit_tiempo_llantas = 0.0
    coche.dano = 0.0
    coche.combustible = coche.F_max
    coche.iniciar_parada()
    assert coche.compuesto == "duro"
    assert coche.desgaste == 1.0
    assert coche.paradas_pits == 1


def test_desgaste_por_compuesto():
    """Compara W tras un paso de aceleración recta con las mismas condiciones."""
    coches = [Coches(compuesto=nombre) for nombre in ("blando", "medio", "duro")]
    for coche in coches:
        coche.paso((0.0, 10.0))
    assert 0 < coches[0].desgaste < coches[1].desgaste < coches[2].desgaste < 1


def test_plan_serializado_y_muro():
    """Comprueba la configuración JSON, la selección por parada y su último valor."""
    original = Hiperparametros(
        pits=HiperparametrosPits(compuesto_inicial="duro", plan_compuestos=("blando", "medio")),
    )
    config = Hiperparametros.desde_dict(json.loads(json.dumps(original.a_dict())))
    assert config == original
    coche = Coches(**config.a_kwargs_coches())
    coche._s_ultimo = coche.pit_entrada_s
    assert coche.decidir_muro()["compuesto"] == "duro"
    coche.desgaste = 0.5
    for indice, esperado in enumerate(("blando", "medio", "medio")):
        coche.paradas_pits = indice
        assert coche.decidir_muro()["compuesto"] == esperado
    coche.plan_compuestos = ()
    assert coche.decidir_muro()["compuesto"] == "duro"


@pytest.mark.parametrize("cambio_ruedas", [True, False])
def test_compuesto_al_completar_parada(cambio_ruedas):
    """Ejecuta el servicio y comprueba cuándo se adopta el compuesto y se restaura W."""
    coche = Coches(compuesto="blando", plan_compuestos=("duro",), cambio_ruedas=cambio_ruedas)
    coche._s_ultimo = coche.pit_entrada_s
    coche.desgaste = 0.5
    coche.combustible -= 1.0
    assert coche.entrar_pits()
    coche.iniciar_parada()
    for _ in range(1000):
        if not coche.en_parada:
            break
        assert coche.estado_pits()["compuesto"] == "blando"
        coche.paso((0.0, 0.0))
    assert coche.paradas_pits == 1
    assert coche.compuesto == ("duro" if cambio_ruedas else "blando")
    assert coche.desgaste == (1.0 if cambio_ruedas else 0.5)
    if cambio_ruedas:
        assert (coche.mu_compuesto, coche.k_comp) == (0.92, 0.6)
    coche.reset(seed=42)
    assert coche.compuesto == "blando"


def test_valores_invalidos_y_defectos():
    """Rechaza nombres y planes inválidos y comprueba la configuración por defecto."""
    with pytest.raises(ValueError, match="Compuesto"):
        Coches(compuesto="lluvia")
    with pytest.raises(ValueError, match="compuesto_inicial"):
        HiperparametrosPits(compuesto_inicial="lluvia")
    with pytest.raises(ValueError, match="Compuesto"):
        HiperparametrosPits(plan_compuestos=("medio", "lluvia"))
    with pytest.raises(ValueError, match="plan_compuestos"):
        Coches(plan_compuestos="medio")
    for coche in (Coches(), Coches(**Hiperparametros().a_kwargs_coches())):
        coche._s_ultimo = coche.pit_entrada_s
        coche.desgaste = 0.5
        assert coche.compuesto == coche.decidir_muro()["compuesto"] == "medio"
