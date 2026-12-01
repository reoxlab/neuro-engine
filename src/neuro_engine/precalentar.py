"""Precalentamiento (warmup) de los núcleos Numba del motor.

Las funciones ``@njit`` se compilan con JIT en su primera llamada. Con
``cache=True`` la compilación queda en disco y los arranques siguientes la
reutilizan, pero en una caché fría (primer uso tras clonar, tras tocar el
código o con ``NUMBA_CACHE_DIR`` vacío) el primer episodio paga ~1 s de
compilación repartida entre sus pasos. Esta rutina dispara esa compilación
de forma explícita y controlada al arranque, con entradas representativas,
antes de que empiece el trabajo real.

Uso::

    from neuro_engine.precalentar import precalentar
    tiempos = precalentar()  # dict {nombre_nucleo: segundos}

o desde el paquete::

    import neuro_engine
    neuro_engine.precalentar()

La rutina es pura: las llamadas usan entradas fijas, no tocan ningún RNG
ni estado global, y descartan los resultados, así que no cambia la
semántica de la simulación ni el determinismo (misma semilla -> misma
aptitud/trayectoria).

Extensibilidad (para el trabajador de paralelización): cada núcleo nuevo
con ``@njit`` (p. ej. un kernel con ``prange``/``parallel=True``) se añade
al registro con el decorador :func:`registrar`::

    @registrar("mi_kernel_par")
    def _calentar_mi_kernel_par() -> None:
        mi_kernel_par(np.zeros(10, dtype=np.float64))

El registro es una lista ordenada (:data:`KERNELS`); :func:`precalentar`
los ejecuta en ese orden y devuelve el tiempo de cada uno. Si un núcleo
falla al calentar, la excepción se propaga (fallo rápido en el arranque,
no un parón silencioso a mitad del entrenamiento).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from .ambientes.naves import _rayos_contra_circulos, rayo_circulo
from .clima import (
    _splitmix64,
    factor_mu_clima,
    factor_mu_lluvia,
    factor_mu_nieve,
    factor_visibilidad,
    ruido_rayo,
)
from .flota import (
    Flota,
    evaluar_flota_jit,
    paso_flota_jit,
    rayos_lote_jit,
    viento_lote_jit,
)
from .colisiones import (
    obb_choca_muros_jit,
    obb_vs_obb_jit,
    obb_vs_segmento_jit,
)
from .pista import pista_por_defecto, proyectar_jit, punto_en_jit
from .rayos import (
    rayo_segmento,
    rayo_sphere_tracing_jit,
    rayos_distancia,
    rayos_sphere_tracing,
    sdf_pista_jit,
)
from .red import Red

__all__ = ["KERNELS", "NUCLEOS_SOLO_COCHES", "precalentar", "registrar"]

#: Registro ordenado de núcleos a calentar: (nombre, callable sin args).
#: Los callables se definen abajo con entradas representativas y se anotan
#: con :func:`registrar`. Los núcleos nuevos se añaden aquí mismo.
KERNELS: list[tuple[str, Callable[[], Any]]] = []

#: Núcleos que solo usa el ambiente coches (flota por lotes + clima):
#: ``entrenar.main()`` los omite al calentar para otros ambientes.
NUCLEOS_SOLO_COCHES: frozenset[str] = frozenset(
    {
        "factor_mu_lluvia",
        "factor_mu_nieve",
        "factor_mu_clima",
        "factor_visibilidad",
        "_splitmix64",
        "ruido_rayo",
        "rayos_lote_jit",
        "rayo_sphere_tracing_jit",
        "rayos_sphere_tracing",
        "sdf_pista_jit",
        "viento_lote_jit",
        "paso_flota_jit",
        "evaluar_flota_jit",
    }
)


def registrar(nombre: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    """Registra una función de calentamiento en :data:`KERNELS`.

    Args:
        nombre: Nombre con el que el núcleo aparece en el dict de tiempos
            que devuelve :func:`precalentar` (usar el nombre de la función
            njit que calienta).

    Returns:
        Decorador que registra la función y la devuelve sin modificar.
    """

    def _decorador(fn: Callable[[], Any]) -> Callable[[], Any]:
        KERNELS.append((nombre, fn))
        return fn

    return _decorador


# ---------------------------------------------------------------------------
# Entradas representativas (formas y dtypes idénticos a los del uso real).
# ---------------------------------------------------------------------------

#: 7 ángulos de rayo como los de Coches (-85..85 deg) y 24 segmentos.
_ANGULOS_RAYOS: np.ndarray = np.deg2rad(
    np.array([-85.0, -50.0, -22.0, 0.0, 22.0, 50.0, 85.0], dtype=np.float64)
)
_SEGMENTOS_RAYOS: np.ndarray = np.ascontiguousarray(
    np.array(
        [
            [0.0, -10.0, 10.0, -10.0],
            [10.0, -10.0, 10.0, 10.0],
            [10.0, 10.0, 0.0, 10.0],
            [0.0, 10.0, -10.0, 10.0],
            [-10.0, 10.0, -10.0, -10.0],
            [-10.0, -10.0, 0.0, -10.0],
        ]
        * 4,
        dtype=np.float64,
    )
)


def _pista_calibracion():
    """Pista por defecto (131 vértices); sus muros/centro son las entradas
    reales de ``proyectar_jit``, ``punto_en_jit`` y ``obb_choca_muros_jit``."""
    return pista_por_defecto()


@registrar("rayo_segmento")
def _calentar_rayo_segmento() -> float:
    return rayo_segmento(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0)


@registrar("sdf_pista_jit")
def _calentar_sdf_pista_jit() -> tuple[float, int]:
    """Precalienta ``sdf_pista_jit`` (SDF en el origen, pista por defecto).

    Returns:
        Tupla ``(sdf, idx)`` con la SDF y el segmento central más cercano.
    """
    pista = _pista_calibracion()
    return sdf_pista_jit(0.0, 0.0, pista.centro, pista.sdf_margen)


@registrar("rayo_sphere_tracing_jit")
def _calentar_rayo_sphere_tracing_jit() -> tuple[float, int, bool]:
    """Precalienta ``rayo_sphere_tracing_jit`` (rayo +X, pista por defecto).

    Usa ``eps`` 1 cm y un cap de 96 pasos, los valores de producción.

    Returns:
        Tupla ``(t, n_pasos, fallback)`` del rayo de calentamiento.
    """
    pista = _pista_calibracion()
    muros = pista.muros()
    return rayo_sphere_tracing_jit(
        0.0, 0.0, 1.0, 0.0, pista.centro, pista.sdf_margen, muros, 35.0,
        0.01, 96,
    )


@registrar("rayos_sphere_tracing")
def _calentar_rayos_sphere_tracing() -> np.ndarray:
    """Precalienta ``rayos_sphere_tracing`` (7 rayos, pista por defecto).

    Returns:
        Arreglo 1D con la distancia de impacto por ángulo de
        ``_ANGULOS_RAYOS``.
    """
    pista = _pista_calibracion()
    muros = pista.muros()
    return rayos_sphere_tracing(
        0.0, 0.0, _ANGULOS_RAYOS, pista.centro, pista.sdf_margen, muros, 35.0
    )


@registrar("rayos_distancia")
def _calentar_rayos_distancia() -> np.ndarray:
    return rayos_distancia(0.0, 0.0, _ANGULOS_RAYOS, _SEGMENTOS_RAYOS, 21.0)


@registrar("forward_jit")
def _calentar_forward_jit() -> np.ndarray:
    """Devuelve tres salidas de una red 13→6→3 con genoma y observación a cero.

    No recibe parámetros. Numba reutiliza la firma para otros anchos con
    los mismos tipos de entrada.
    """
    from .hiperparametros import ENGINE_DEFECTO

    red = Red([13, ENGINE_DEFECTO.n_oculta, 3])
    return red.forward(
        np.zeros(red.n_parametros, dtype=np.float64),
        np.zeros(13, dtype=np.float64),
    )


@registrar("proyectar_jit")
def _calentar_proyectar_jit() -> tuple[float, float, int]:
    pista = _pista_calibracion()
    return proyectar_jit(0.0, 0.0, pista.centro, pista.acumulado)


@registrar("punto_en_jit")
def _calentar_punto_en_jit() -> tuple[float, float, float]:
    pista = _pista_calibracion()
    return punto_en_jit(10.0, pista.centro, pista.acumulado)


@registrar("obb_vs_segmento_jit")
def _calentar_obb_vs_segmento_jit() -> bool:
    return obb_vs_segmento_jit(0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, -1.0, 0.0, 1.0)


@registrar("obb_vs_obb_jit")
def _calentar_obb_vs_obb_jit() -> bool:
    return obb_vs_obb_jit(
        0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 5.0, 0.0, 1.0, 0.0, 2.0, 1.0
    )


@registrar("obb_choca_muros_jit")
def _calentar_obb_choca_muros_jit() -> bool:
    pista = _pista_calibracion()
    muros = pista.muros()  # (2n, 4): muro izquierdo + muro derecho.
    return obb_choca_muros_jit(0.0, 0.0, 1.0, 0.0, 2.0, 1.0, muros, 131, 0, 2)


@registrar("rayo_circulo")
def _calentar_rayo_circulo() -> float:
    return rayo_circulo(0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 1.0)


@registrar("_rayos_contra_circulos")
def _calentar_rayos_contra_circulos() -> np.ndarray:
    circulos = np.ascontiguousarray(
        np.array([[5.0, 0.0, 1.0], [0.0, 5.0, 1.0]], dtype=np.float64)
    )
    return _rayos_contra_circulos(
        0.0,
        0.0,
        np.ones(7, dtype=np.float64),
        np.zeros(7, dtype=np.float64),
        circulos,
        15.0,
    )


@registrar("factor_mu_lluvia")
def _calentar_factor_mu_lluvia() -> float:
    return factor_mu_lluvia(5.0)


@registrar("factor_mu_nieve")
def _calentar_factor_mu_nieve() -> float:
    return factor_mu_nieve(2.0)


@registrar("factor_mu_clima")
def _calentar_factor_mu_clima() -> float:
    return factor_mu_clima(5.0, 2.0)


@registrar("factor_visibilidad")
def _calentar_factor_visibilidad() -> float:
    return factor_visibilidad(2.0)


@registrar("_splitmix64")
def _calentar_splitmix64() -> np.uint64:
    return _splitmix64(np.uint64(1))


@registrar("ruido_rayo")
def _calentar_ruido_rayo() -> float:
    return ruido_rayo(42, 3, 1, 5.0)


def _flota_calibracion() -> Flota:
    """Flota representativa (4 autos, Mónaco seco + viento, red v3).

    La plantilla es un ``Coches`` con viento y clima de Mónaco; los
    genomas a cero chocan pronto, así que calentar la evaluación completa
    es barato. Se construye una flota nueva por núcleo para no compartir
    estado entre calentamientos.
    """
    from .ambientes.coches import Coches
    from .registro_pistas import pista_por_nombre

    plantilla = Coches(
        pista=pista_por_nombre("monaco"),
        clave_clima="monaco",
        semilla_clima=42,
    )
    return Flota(
        plantilla,
        np.zeros((4, plantilla.red.n_parametros), dtype=np.float64),
        semillas_episodio=np.arange(4, dtype=np.int64),
    )


@registrar("rayos_lote_jit")
def _calentar_rayos_lote_jit() -> np.ndarray:
    """Precalienta ``rayos_lote_jit`` (4 autos, 7 rayos, pista por defecto).

    Returns:
        Arreglo ``(4, 7)`` con las distancias de impacto del lote.
    """
    pista = _pista_calibracion()
    muros = pista.muros()
    distancias = np.zeros((4, 7), dtype=np.float64)
    pasos = np.zeros((4, 7), dtype=np.int64)
    fallbacks = np.zeros((4, 7), dtype=np.int64)
    rayos_lote_jit(
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        _ANGULOS_RAYOS,
        pista.centro,
        pista.sdf_margen,
        muros,
        35.0,
        distancias,
        pasos,
        fallbacks,
    )
    return distancias


@registrar("viento_lote_jit")
def _calentar_viento_lote_jit() -> np.ndarray:
    from .viento import CampoViento

    campo = CampoViento(7)
    campo.fijar_tunel(331.31, 418.31)
    salida = np.zeros((4, 2), dtype=np.float64)
    viento_lote_jit(
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        np.ascontiguousarray(campo.base, dtype=np.float64),
        np.ascontiguousarray(campo.amplitudes, dtype=np.float64),
        np.ascontiguousarray(campo.kx, dtype=np.float64),
        np.ascontiguousarray(campo.ky, dtype=np.float64),
        np.ascontiguousarray(campo.omegas, dtype=np.float64),
        np.ascontiguousarray(campo.fases, dtype=np.float64),
        np.ascontiguousarray(campo.direcciones, dtype=np.float64),
        331.31,
        418.31,
        float(campo.factor_tunel),
        1,
        salida,
    )
    return salida


@registrar("paso_flota_jit")
def _calentar_paso_flota_jit() -> None:
    _flota_calibracion().paso()


@registrar("evaluar_flota_jit")
def _calentar_evaluar_flota_jit() -> tuple[np.ndarray, list, np.ndarray]:
    return _flota_calibracion().evaluar()


# Referencias para que el linter no marque como no usados los nombres
# importados que solo se calientan vía los métodos de Flota.
_ = (evaluar_flota_jit, paso_flota_jit)


def precalentar(
    solo: Iterable[str] | None = None,
    verbose: bool = False,
) -> dict[str, float]:
    """Compila (o carga de la caché) todos los núcleos Numba registrados.

    Cada entrada del registro se ejecuta una vez con entradas
    representativas; el resultado se descarta. Con la caché de Numba fría
    esto dispara la compilación JIT; con la caché caliente solo carga el
    código ya compilado desde disco.

    Args:
        solo: Si se pasa, solo se calientan los núcleos cuyos nombres están
            en este iterable (útil para probar un núcleo concreto).
        verbose: Si es ``True``, imprime una línea por núcleo con su tiempo.

    Returns:
        Diccionario ``{nombre_nucleo: segundos}`` en el orden del registro.

    Raises:
        Exception: Propaga cualquier error de un núcleo al calentar (fallo
            rápido: mejor en el arranque que a mitad del entrenamiento).
    """
    wanted = None if solo is None else set(solo)
    tiempos: dict[str, float] = {}
    for nombre, fn in KERNELS:
        if wanted is not None and nombre not in wanted:
            continue
        inicio = time.perf_counter()
        fn()
        segundos = time.perf_counter() - inicio
        tiempos[nombre] = segundos
        if verbose:
            print(f"  precalentar {nombre}: {segundos:.3f} s")
    return tiempos
