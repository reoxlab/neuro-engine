"""Configuración compartida del motor, el muro y las sesiones."""

from dataclasses import asdict, dataclass, field, fields
from types import MappingProxyType

from .evolucion import ConfigEvolucion

# Tope combinado motor + muro en parámetros. El motor por defecto es hoy
# 13->h->3 (71/88/105 parámetros) y con h=6 (105) ya supera el tope por sí
# solo; subir el tope a 105 es decisión pendiente de Francisco, así que el
# tope se deja en 98 y la contabilidad debe contar la red real (M2).
TOPE_PARAMETROS_COMBINADO = 98
ANCHOS_OCULTOS = (4, 5, 6)
CAMPOS_COCHE_ENGINE = (
    "n_oculta", "stall_pasos", "stall_avance_min", "bonus_vuelta",
    "coef_a", "coef_b", "coef_c", "coef_d",
)

# Valores fijos aprobados por Francisco Peña Gallardo el 2026-12-01.
COMPUESTOS = MappingProxyType({
    "blando": MappingProxyType({"mu": 1.10, "desgaste": 1.8}),
    "medio": MappingProxyType({"mu": 1.00, "desgaste": 1.0}),
    "duro": MappingProxyType({"mu": 0.92, "desgaste": 0.6}),
})


def validar_compuesto(nombre: str) -> str:
    """Devuelve el nombre aprobado o lanza ValueError si no está en la tabla."""
    if not isinstance(nombre, str) or nombre not in COMPUESTOS:
        raise ValueError(f"Compuesto inválido: {nombre!r}.")
    return nombre


def validar_plan_compuestos(plan: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Valida el plan por parada y devuelve una tupla, incluida la opción vacía."""
    if not isinstance(plan, (tuple, list)):
        raise ValueError("plan_compuestos debe ser una secuencia de nombres.")
    return tuple(validar_compuesto(nombre) for nombre in plan)


# Catálogo del reglamento. Los valores físicos siguen en sus módulos de origen.
REGLAMENTO = MappingProxyType({
    nombre: MappingProxyType({"es_reglamento": True})
    for nombre in (
        "pit_v_max", "pit_long_entrada",
        "pit_long_salida", "pit_semiancho", "pit_separacion", "d_umbral_retiro",
        "k_dano", "k_fuga", "DANO_DEGRADA_FRENO", "DANO_DEGRADA_GIRO",
        "DANO_DEGRADA_VMAX", "DT", "LARGO_AUTO", "ANCHO_AUTO", "v_max", "v_min",
        "omega_max", "a_lat_max", "tau_acel", "tau_freno", "M_BASE", "C0", "C1",
        "C2", "k_rodadura", "k_desgaste", "F_max",
        "AUTOS_POR_HEAT", "CLASIFICACION_MIN_VUELTAS", "VUELTAS_CORTO",
        "GRACIA_TRAS_PRIMERO_PASOS", "semillas_oficiales",
    )
})


def parametros_engine(h: int, n_salidas: int = 2, n_entradas: int = 13) -> int:
    """Cuenta pesos y sesgos de una red n_entradas→h→n_salidas.

    h es el ancho oculto positivo y n_salidas es 2 (legacy, velocidad
    objetivo) o 3 (pedales: dirección, acelerador y freno). Con 13
    entradas y 2 salidas da 66/82/98 para h=4/5/6; con 3 salidas, la
    red real por defecto, da 71/88/105. Los defectos (2 salidas, 13
    entradas) son por compatibilidad con el entrenamiento (heats) y el
    juego, que trabajan con genomas de 2 salidas y observación v4; quien
    cuente otra arquitectura debe pasar sus valores reales (m-rev1: con
    legacy las entradas son 8, no 13).
    """
    if type(h) is not int or h < 1:
        raise ValueError("El ancho oculto debe ser un entero positivo.")
    if n_salidas not in (2, 3):
        raise ValueError("n_salidas debe ser 2 o 3.")
    if type(n_entradas) is not int or n_entradas < 1:
        raise ValueError("n_entradas debe ser un entero positivo.")
    return (n_entradas + 1) * h + (h + 1) * n_salidas


def presupuesto_pits(h: int, n_salidas: int = 2, n_entradas: int = 13) -> int:
    """Devuelve los parámetros disponibles para el muro con h neuronas ocultas.

    Puede ser negativo: con la red de 3 salidas y h=6 el motor solo ya
    suma 105, por encima del tope 98, así que no queda presupuesto.
    """
    return TOPE_PARAMETROS_COMBINADO - parametros_engine(h, n_salidas, n_entradas)


def validar_tope(
    n_oculta: int, parametros_pits: int = 0, n_salidas: int = 2, n_entradas: int = 13
) -> None:
    """Valida que motor (n_entradas→n_oculta→n_salidas) y muro sumen el tope.

    Devuelve None o lanza ValueError. Los defectos (2 salidas, 13
    entradas) corresponden al entrenamiento y al juego; el motor por
    defecto (3 salidas, 105 parámetros con h=6) supera el tope 98 y no
    pasa esta validación mientras Francisco no decida subir el tope a 105.
    El mensaje incluye literalmente "98 parámetros" porque el test del
    juego test_config_rechaza_ajustes_invalidos lo exige (M-rev1).
    """
    motor = parametros_engine(n_oculta, n_salidas, n_entradas)
    if (
        type(parametros_pits) is not int
        or not 0 <= parametros_pits <= presupuesto_pits(n_oculta, n_salidas, n_entradas)
    ):
        raise ValueError(
            f"Motor ({motor}) y muro ({parametros_pits}) suman "
            f"{motor + parametros_pits} parámetros, por encima del tope "
            f"de {TOPE_PARAMETROS_COMBINADO} parámetros."
        )


def _campo(defecto, ui, optuna=None, *, opciones=False, fase=None, tipo=None):
    """Devuelve un campo con defecto, rango de UI y dominio de búsqueda por fase.

    Opciones distingue categorías de intervalos cerrados. Sin dominio Optuna
    el campo se mantiene fijo durante el estudio. Tipo indica el tipo
    cuando el defecto no lo determina.
    """
    return field(default=defecto, metadata={
        "ui": ui, "optuna": optuna, "opciones": opciones, "fase": fase, "tipo": tipo,
    })


def _validar(config) -> None:
    """Valida los campos de config por tipo y dominio. Devuelve None si son válidos."""
    for campo in fields(config):
        valor = getattr(config, campo.name)
        dominio = campo.metadata.get("ui")
        tipo = campo.metadata.get("tipo") or type(campo.default)
        if dominio is None:
            continue
        if valor is None and campo.default is None:
            continue
        if campo.name == "plan_compuestos":
            validar_plan_compuestos(valor)
            continue
        if campo.metadata["opciones"]:
            valido = type(valor) is tipo and valor in dominio
        else:
            tipos = (int, float) if tipo is float else (tipo,)
            valido = type(valor) in tipos and dominio[0] <= valor <= dominio[1]
        if not valido:
            raise ValueError(f"{campo.name} fuera de dominio {dominio}: {valor!r}.")


@dataclass(frozen=True)
class HiperparametrosEngine:
    """Ajustes evolutivos, arquitectura, aptitud y estancamiento."""

    tam_poblacion: int = _campo(200, (8, 200), (50, 200), fase=1)
    p_mut: float = _campo(0.35, (0.05, 1.0), (0.10, 0.60), fase=1)
    sigma_ini: float = _campo(0.25, (0.05, 1.0), (0.10, 0.50), fase=1)
    sigma_fin: float = _campo(0.05, (0.01, 0.50), (0.01, 0.15), fase=1)
    decaimiento: str = _campo("lineal", ("lineal", "exponencial"),
                             ("lineal", "exponencial"), opciones=True, fase=1)
    torneo_k: int = _campo(4, (1, 20), (2, 8), fase=1)
    n_elites: int = _campo(4, (0, 20), (0, 8), fase=1)
    n_exploradores: int = _campo(2, (0, 20), (0, 6), fase=1)
    sigma_explorador: float = _campo(0.5, (0.05, 2.0), (0.20, 1.00), fase=1)
    escala_ini: float = _campo(0.7, (0.1, 2.0), (0.30, 1.00), fase=1)
    n_oculta: int = _campo(6, ANCHOS_OCULTOS, ANCHOS_OCULTOS, opciones=True, fase=1)
    coef_a: float = _campo(1.0, (0.5, 2.0))
    coef_b: float = _campo(25.0, (0, 100), (0.0, 50.0), fase=2)
    coef_c: float = _campo(0.0, (0, 1000), (0.0, 500.0), fase=2)
    coef_d: float = _campo(50.0, (0, 200), (0.0, 150.0), fase=2)
    bonus_vuelta: float = _campo(500.0, (0, 2000), (0.0, 1000.0), fase=2)
    stall_pasos: int = _campo(180, (60, 600), (60, 600), fase=1)
    stall_avance_min: float = _campo(1.0, (0.5, 3.0), (0.5, 3.0), fase=1)

    def __post_init__(self) -> None:
        """Valida los rangos y las relaciones entre atributos. Devuelve None."""
        _validar(self)
        # El entrenamiento (heats) fuerza redes de 2 salidas, así que el
        # tope se valida con n_salidas=2 (defecto).
        validar_tope(self.n_oculta)
        if self.sigma_fin > self.sigma_ini:
            raise ValueError("sigma_fin debe ser menor o igual a sigma_ini.")
        if self.n_elites + self.n_exploradores >= self.tam_poblacion:
            raise ValueError("Élites y exploradores deben dejar espacio para descendientes.")


@dataclass(frozen=True)
class HiperparametrosPits:
    """Estrategia del muro por reglas, con combustible en kg y distancias en m."""

    pit_umbral_desgaste: float = _campo(0.6, (0.1, 0.95), (0.30, 0.90), fase=2)
    pit_consumo_vuelta: float = _campo(25.0, (5, 60), (15.0, 35.0), fase=2)
    pit_margen_combustible: float = _campo(5.0, (0, 30), (0.0, 15.0), fase=2)
    d_umbral_parada: float = _campo(0.7, (0.3, 0.95), (0.50, 0.90), fase=2)
    pit_ventana_decision: float = _campo(80.0, (10, 200), (20.0, 150.0), fase=2)
    gas_objetivo_frac: float = _campo(1.0, (0.5, 1.0), (0.5, 1.0), fase=2)
    cambio_ruedas: bool = _campo(True, (True, False), (True, False), opciones=True, fase=2)
    reparar_en_parada: bool = _campo(True, (True, False), (True, False), opciones=True, fase=2)
    compuesto_inicial: str = _campo("medio", tuple(COMPUESTOS), opciones=True)
    plan_compuestos: tuple[str, ...] = _campo(("medio",), tuple(COMPUESTOS), opciones=True)
    pit_caudal: float = _campo(40.0, (10, 80), (20.0, 60.0), fase=2)
    pit_tiempo_llantas: float = _campo(2.0, (0.5, 5.0), (1.5, 3.0), fase=2)
    k_rep: float = _campo(4.0, (0, 12), (2.0, 8.0), fase=2)

    def __post_init__(self) -> None:
        """Valida el muro y normaliza el plan de JSON a tupla. Devuelve None."""
        _validar(self)
        object.__setattr__(self, "plan_compuestos", tuple(self.plan_compuestos))


@dataclass(frozen=True)
class HiperparametrosSesion:
    """Pista, duración y semilla. None en max_pasos deja elegir al ambiente."""

    pista: str = "monaco"
    generaciones: int = _campo(27, (1, 200))
    semilla: int = _campo(42, (0, 999999))
    tam_heat: int = _campo(20, (1, 20), (5, 20), fase=2)
    max_pasos: int | None = _campo(None, (60, 20000), (3000, 12000), fase=2, tipo=int)

    def __post_init__(self) -> None:
        """Valida la sesión y el identificador de pista. Devuelve None."""
        _validar(self)
        if not isinstance(self.pista, str) or not self.pista.strip():
            raise ValueError("Se requiere un identificador de pista.")


@dataclass(frozen=True)
class Hiperparametros:
    """Configuración completa de una sesión de entrenamiento."""

    engine: HiperparametrosEngine = field(default_factory=HiperparametrosEngine)
    pits: HiperparametrosPits = field(default_factory=HiperparametrosPits)
    sesion: HiperparametrosSesion = field(default_factory=HiperparametrosSesion)

    def a_config_evolucion(self) -> ConfigEvolucion:
        """Devuelve los ajustes del algoritmo genético en su formato de ejecución."""
        return ConfigEvolucion(**{
            campo.name: getattr(self.engine, campo.name) for campo in fields(ConfigEvolucion)
        })

    def a_kwargs_coches(self) -> dict:
        """Devuelve la arquitectura, aptitud, estancamiento y estrategia para Coches."""
        return {
            **asdict(self.pits),
            **{nombre: getattr(self.engine, nombre) for nombre in CAMPOS_COCHE_ENGINE},
        }

    def a_dict(self) -> dict:
        """Devuelve las tres secciones en un diccionario serializable como JSON."""
        return asdict(self)

    @classmethod
    def desde_dict(cls, d: dict) -> "Hiperparametros":
        """Construye y valida la configuración desde d. Completa campos omitidos."""
        secciones = {"engine": HiperparametrosEngine, "pits": HiperparametrosPits,
                     "sesion": HiperparametrosSesion}
        if not isinstance(d, dict) or d.keys() - secciones.keys():
            raise ValueError("Se esperaban las secciones engine, pits y sesion.")
        try:
            return cls(**{nombre: tipo(**d.get(nombre, {})) for nombre, tipo in secciones.items()})
        except TypeError as exc:
            raise ValueError(f"Campos de hiperparámetros inválidos: {exc}") from exc


ENGINE_DEFECTO = HiperparametrosEngine()
PITS_DEFECTO = HiperparametrosPits()
SESION_DEFECTO = HiperparametrosSesion()
