"""Muro 13→5 con cinco árboles y un costo de 25 nodos.

Cada decisión u hoja cuesta una unidad. El tope combinado es 98:
con el motor por defecto (3 salidas) el motor cuesta 71, 88 y 105
para h=4, 5 y 6, y presupuesto_pits deja 27, 10 y -7 unidades,
respectivamente. Se despliega con h=4 (96 unidades); la escudería v5
con h=6 conserva el muro v1.
"""

from collections.abc import Mapping
from math import inf
from types import MappingProxyType
from typing import TYPE_CHECKING

from .hiperparametros import HiperparametrosPits, validar_tope

if TYPE_CHECKING:
    from .ambientes.coches import Coches

# Por debajo de este daño no se compensa el tiempo de reparación.
DANO_REPARAR = 0.3
# Se adelanta el cambio si queda menos del 75 % de vida de la rueda.
DESGASTE_CAMBIO_TEMPRANO = 0.75
# Se exigen cuatro vueltas para aprovechar el cambio adelantado.
VUELTAS_MIN_CAMBIO_TEMPRANO = 4
# En seco se reserva el duro para tramos de ocho vueltas o más.
VUELTAS_MIN_COMPUESTO_DURO = 8
# Segundos por unidad de daño, igual a DANO_K_REP_DEFECTO.
K_REP = 10.0
# Objetivo de tanque lleno en kg, igual a F_MAX_DEFECTO.
F_MAX_V3 = 120.0


def _caracteristica(nombre, estado):
    """Resuelve nombre en el estado del muro y devuelve su valor comparable.

    Daño, gas en kg y desgaste se leen directamente. La lluvia en mm/h
    se convierte a float.
    Las dos variantes de vueltas sustituyen None por infinito o 99.
    Cambio temprano devuelve 1.0 si el desgaste está por debajo de 0.75
    y quedan al menos cuatro vueltas según la variante de 99, y 0.0 si no.
    """
    if nombre in ("vueltas_restantes_inf", "vueltas_restantes_99"):
        vueltas = estado["vueltas_restantes"]
        if vueltas is None:
            return inf if nombre == "vueltas_restantes_inf" else 99
        return vueltas
    if nombre == "cambio_temprano":
        return float(
            estado["desgaste"] < DESGASTE_CAMBIO_TEMPRANO
            and _caracteristica("vueltas_restantes_99", estado)
            >= VUELTAS_MIN_CAMBIO_TEMPRANO
        )
    if nombre == "lluvia_mm_h":
        return float(estado[nombre])
    return estado[nombre]


def construir_arboles(
    pits: HiperparametrosPits | None = None, F_max: float = F_MAX_V3,
) -> dict:
    """Devuelve los cinco árboles a partir de los umbrales de pits.

    Si pits es None se usan los hiperparámetros por defecto. F_max es
    la capacidad del tanque en kg y se usa en la hoja de tanque lleno.
    """
    if pits is None:
        pits = HiperparametrosPits()
    gas_min = pits.pit_consumo_vuelta + pits.pit_margen_combustible

    def gas_para_vueltas(estado):
        """Devuelve kg para las vueltas del estado más el margen de pits.

        La hoja solo se alcanza con un número conocido entre 2 y 4 vueltas.
        """
        return pits.pit_consumo_vuelta * estado["vueltas_restantes"] + pits.pit_margen_combustible

    def gas_actual(estado):
        """Devuelve los kg de combustible del estado como objetivo sin carga prevista."""
        return estado["gas_kg"]

    def reparar(estado):
        """Devuelve los segundos de reparación proporcionales al daño del estado."""
        return K_REP * estado["dano"]

    return {
        "llamar": {
            "f": "dano", "t": pits.d_umbral_parada, "si": True,
            "no": {
                "f": "gas_kg", "t": gas_min, "no": True,
                "si": {
                    "f": "desgaste", "t": pits.pit_umbral_desgaste,
                    "si": False, "no": True,
                },
            },
        },
        "gas": {
            "f": "vueltas_restantes_inf", "t": 5, "si": F_max,
            "no": {
                "f": "vueltas_restantes_inf", "t": 2,
                "si": gas_para_vueltas, "no": gas_actual,
            },
        },
        "reparacion": {"f": "dano", "t": DANO_REPARAR, "si": reparar, "no": 0.0},
        "ruedas": {
            "f": "desgaste", "t": pits.pit_umbral_desgaste, "no": True,
            "si": {"f": "cambio_temprano", "t": 0.5, "si": True, "no": False},
        },
        "compuesto": {
            "f": "lluvia_mm_h", "op": ">", "t": 0.0, "si": "medio",
            "no": {
                "f": "vueltas_restantes_99", "t": VUELTAS_MIN_COMPUESTO_DURO,
                "si": "duro", "no": "blando",
            },
        },
    }


def _congelar_arboles(valor):
    """Devuelve una vista inmutable de cada diccionario de valor.

    Conserva los literales y las funciones de las hojas.
    """
    if isinstance(valor, Mapping):
        return MappingProxyType({clave: _congelar_arboles(hijo) for clave, hijo in valor.items()})
    return valor


ARBOLES_V3 = _congelar_arboles(construir_arboles())


def contar_nodos(arbol) -> int:
    """Devuelve el número de decisiones y hojas del árbol, incluidas las calculadas."""
    if isinstance(arbol, Mapping) and "f" in arbol:
        return 1 + contar_nodos(arbol["si"]) + contar_nodos(arbol["no"])
    return 1


def evaluar_arbol(arbol, estado):
    """Devuelve la hoja de arbol evaluada sobre estado, sin modificar las entradas.

    Se sigue la rama «si» con >= por defecto o con > si el nodo lo indica.
    Un operador desconocido lanza ValueError. Si la hoja es una función,
    se llama con el estado.
    """
    while isinstance(arbol, Mapping) and "f" in arbol:
        valor = _caracteristica(arbol["f"], estado)
        op = arbol.get("op", ">=")
        if op == ">=":
            cumple = valor >= arbol["t"]
        elif op == ">":
            cumple = valor > arbol["t"]
        else:
            raise ValueError(f"Operador de árbol desconocido: {op!r}.")
        arbol = arbol["si"] if cumple else arbol["no"]
    return arbol(estado) if callable(arbol) else arbol


def decidir_muro_v3(estado: dict, arboles: Mapping | None = None) -> dict:
    """Devuelve las cinco salidas tipadas a partir del estado de 13 entradas.

    arboles permite sustituir los árboles por defecto. La llamada a pits
    expresa la necesidad de parar; el ambiente comprueba la geometría.
    """
    if arboles is None:
        arboles = ARBOLES_V3
    return {
        "llamar_pits": bool(evaluar_arbol(arboles["llamar"], estado)),
        "gas_objetivo_kg": float(evaluar_arbol(arboles["gas"], estado)),
        "tiempo_reparacion_s": float(evaluar_arbol(arboles["reparacion"], estado)),
        "cambio_ruedas": bool(evaluar_arbol(arboles["ruedas"], estado)),
        "compuesto": str(evaluar_arbol(arboles["compuesto"], estado)),
    }


def costo_muro_v3(arboles: Mapping | None = None) -> int:
    """Devuelve el costo en nodos de arboles, o 25 para los árboles por defecto."""
    if arboles is None:
        arboles = ARBOLES_V3
    return sum(contar_nodos(arbol) for arbol in arboles.values())


def validar_muro_v3(
    n_oculta: int,
    arboles: Mapping | None = None,
    n_salidas: int = 3,
    n_entradas: int = 13,
) -> None:
    """Comprueba el tope para n_oculta y arboles, por defecto los de v3.

    n_salidas y n_entradas son las del motor al que se acopla el muro
    (3 salidas y 13 entradas por defecto, el motor actual). Devuelve
    None si cabe y propaga ValueError si se excede el presupuesto.
    """
    validar_tope(
        n_oculta, costo_muro_v3(arboles), n_salidas=n_salidas, n_entradas=n_entradas
    )


def aplicar_decision_muro(coche: "Coches", decision: dict) -> None:
    """Configura el servicio del coche a partir de decision y devuelve None.

    Se recorta el objetivo a la capacidad del tanque. Con capacidad nula
    o negativa se fija una fracción de 0.0. Los segundos de
    reparación habilitan el servicio si son positivos. El compuesto de
    la decisión se guarda como telemetría y además fija el compuesto
    de la parada (_compuesto_parada), que es el que se monta al
    terminar el cambio de llantas; no modifica el agarre ni el
    desgaste hasta ese momento.
    """
    coche.gas_objetivo_frac = (
        0.0 if coche.F_max <= 0.0
        else min(1.0, max(0.0, decision["gas_objetivo_kg"] / coche.F_max))
    )
    coche.cambio_ruedas = bool(decision["cambio_ruedas"])
    coche.reparar_en_parada = decision["tiempo_reparacion_s"] > 0
    coche._muro_compuesto = str(decision["compuesto"])
    coche._compuesto_parada = str(decision["compuesto"])
