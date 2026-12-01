"""Sonda de selección v6: varias repeticiones largas para ordenar la escudería.

La sonda corta de la v5 (un solo heat de 6000 pasos, ~100 s) ordenaba por
una única aptitud y premiaba al que farmeaba adelantamientos en tráfico
cerrado: 25 puntos por rebase hacen que 43 rebases valgan 1075 puntos,
casi una vuelta completa (594.51 m de progreso + 500 de bonus). La sonda v6
corre cada genoma en varios heats largos de 18000 pasos (~300 s, unas 7
vueltas al ritmo del ganador oficial) con particiones distintas y ordena
primero por vueltas medias: un rebase de suerte no compensa una vuelta
menos. Los coeficientes se leen siempre de ``Hiperparametros``; este
módulo no define ninguno.

Una sonda completa tarda ~21 min con la población entera, así que cada
repetición deja su progreso en consola y, si se pasa ``checkpoint``,
guarda sus matrices parciales tras cada repetición: si el proceso muere,
la siguiente llamada retoma desde la repetición siguiente en vez de
empezar de cero, con los mismos números bit a bit (cada repetición usa su
propia ``SeedSequence([42, 999, r])`` y no depende de las anteriores).
"""

from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .entrenamiento_heats import AUTOS_POR_HEAT, evaluar_poblacion_heats
from .hiperparametros import ENGINE_DEFECTO, Hiperparametros, HiperparametrosEngine
from .registro_pistas import pista_por_nombre

# Valores por defecto de la sonda v6: 3 heats de 18000 pasos (~300 s).
SONDA_V6_N_HEATS = 3
SONDA_V6_MAX_PASOS = 18000
SONDA_V6_TAM_HEAT = AUTOS_POR_HEAT
SONDA_V6_SEMILLA_BASE = 42
SONDA_V6_SEMILLA_EXPORTACION = 999

# Versión del formato del checkpoint parcial de la sonda (npz). La v2
# añade la huella de los ajustes del evaluador (m3): un checkpoint v1 se
# rechaza por versión y la sonda empieza de cero.
VERSION_CHECKPOINT_SONDA = 2


def _motor_de(hiperparametros: Hiperparametros | HiperparametrosEngine | None) -> HiperparametrosEngine:
    """Devuelve la sección de motor de hiperparametros o el defecto si es None.

    Acepta la configuración completa o solo su sección de motor, para que la
    sonda se pueda llamar con lo que el llamador ya tenga a mano. Si recibe
    otro tipo, lanza TypeError en lugar de inventar coeficientes.
    """
    if hiperparametros is None:
        return ENGINE_DEFECTO
    if isinstance(hiperparametros, Hiperparametros):
        return hiperparametros.engine
    if isinstance(hiperparametros, HiperparametrosEngine):
        return hiperparametros
    raise TypeError("hiperparametros debe ser Hiperparametros, HiperparametrosEngine o None.")


def _defectos_heat(hiperparametros: Hiperparametros | HiperparametrosEngine | None) -> dict:
    """Devuelve los ajustes del evaluador que aporta un Hiperparametros completo.

    Con un Hiperparametros: la estrategia de pits como dict, la pista y la
    clave de clima desde .sesion.pista, el tamaño de heat desde
    .sesion.tam_heat y el límite de pasos desde .sesion.max_pasos cuando no
    es None. Con un HiperparametrosEngine o None devuelve un dict vacío:
    solo el motor aporta valores. .sesion.semilla y .sesion.generaciones no
    se usan: las semillas de la sonda son fijas ([42, 999, r]) y la sonda
    no entrena generaciones. El llamador pasa estos defectos al evaluador
    salvo que los sobrescriba con ajustes explícitos.
    """
    if not isinstance(hiperparametros, Hiperparametros):
        return {}
    sesion = hiperparametros.sesion
    # La pista se resuelve una vez: la clave de clima es la canónica de
    # esa pista, no el texto de sesion.pista (que admite alias como
    # "defecto" que normalizar_clave no reconoce).
    pista = pista_por_nombre(sesion.pista)
    defectos = {
        "pits": asdict(hiperparametros.pits),
        "pista": pista,
        "clave_clima": pista.clave_pista,
        "tam_heat": sesion.tam_heat,
    }
    if sesion.max_pasos is not None:
        defectos["max_pasos"] = sesion.max_pasos
    return defectos


def _huella_poblacion(poblacion: np.ndarray) -> str:
    """Devuelve el sha256 de la forma y los bytes de la población.

    Sirve para rechazar un checkpoint guardado con otra población: las
    matrices parciales solo valen para la población que las produjo.
    """
    resumen = hashlib.sha256()
    resumen.update(repr(poblacion.shape).encode("utf-8"))
    resumen.update(poblacion.tobytes())
    return resumen.hexdigest()


def _huella_ajustes(motor: HiperparametrosEngine, ajustes: dict) -> str:
    """Devuelve el sha256 de los parámetros efectivos del evaluador.

    Cubre el motor (coeficientes, bonus, stall, ancho oculto), la
    estrategia de pits, la pista y la clave de clima: dos sondas con la
    misma población y los mismos parámetros de repetición pero distinta
    configuración del evaluador no deben compartir checkpoint, porque sus
    repeticiones no serían comparables. Los valores se canonizan con repr
    para que la huella sea estable entre procesos; progreso_heat (una
    función) no se incluye porque no afecta a los números. Una huella
    distinta por un valor no serializable solo provoca un reinicio con
    aviso, nunca una mezcla silenciosa.
    """
    pista = ajustes.get("pista")
    canonicos = {
        "motor": asdict(motor),
        "pits": ajustes.get("pits"),
        "pista": (
            None
            if pista is None
            else (
                getattr(pista, "clave_pista", None),
                pista.longitud_total,
                pista.semiancho,
            )
        ),
        "clave_clima": ajustes.get("clave_clima"),
        "extras": {
            nombre: repr(valor)
            for nombre, valor in sorted(ajustes.items())
            if nombre not in ("pits", "pista", "clave_clima", "progreso_heat")
        },
    }
    return hashlib.sha256(repr(canonicos).encode("utf-8")).hexdigest()


def _guardar_checkpoint_sonda(
    ruta: str | Path,
    *,
    poblacion: np.ndarray,
    n_heats: int,
    max_pasos: int,
    tam_heat: int,
    semilla_base: int,
    semilla_exportacion: int,
    huella_ajustes: str,
    aptitudes: np.ndarray,
    vueltas: np.ndarray,
    adelantamientos: np.ndarray,
    choques: np.ndarray,
    semillas: list,
    repeticiones_completadas: int,
) -> Path:
    """Guarda el estado parcial de la sonda en ruta (npz, escritura atómica).

    Escribe primero en un temporal del mismo directorio y lo mueve con
    os.replace, así que un proceso interrumpido a mitad de escritura no
    deja un checkpoint corrupto: queda el anterior o no queda ninguno. El
    temporal se deja en modo 0644 antes del reemplazo, para que el
    checkpoint quede legible sea cual sea el umask. Las filas de las
    matrices por encima de repeticiones_completadas aún no son válidas; la
    reanudación las sobrescribe. Devuelve la ruta.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = {
        "version": np.int64(VERSION_CHECKPOINT_SONDA),
        "huella_poblacion": np.array(_huella_poblacion(poblacion)),
        "n_heats": np.int64(n_heats),
        "max_pasos": np.int64(max_pasos),
        "tam_heat": np.int64(tam_heat),
        "semilla_base": np.int64(semilla_base),
        "semilla_exportacion": np.int64(semilla_exportacion),
        "huella_ajustes": np.array(huella_ajustes),
        "repeticiones_completadas": np.int64(repeticiones_completadas),
        "aptitudes": np.asarray(aptitudes, dtype=np.float64),
        "vueltas": np.asarray(vueltas, dtype=np.int64),
        "adelantamientos": np.asarray(adelantamientos, dtype=np.int64),
        "choques": np.asarray(choques, dtype=np.int64),
        "semillas": np.array(semillas, dtype=np.int64),
    }
    descriptor, temporal = tempfile.mkstemp(
        prefix=ruta.name + ".", suffix=".tmp", dir=str(ruta.parent))
    try:
        with os.fdopen(descriptor, "wb") as manejador:
            np.savez_compressed(manejador, **datos)
        os.chmod(temporal, 0o644)
        os.replace(temporal, ruta)
    except BaseException:
        try:
            os.unlink(temporal)
        except OSError:
            pass
        raise
    return ruta


def _cargar_checkpoint_sonda(
    ruta: str | Path,
    *,
    poblacion: np.ndarray,
    n_heats: int,
    max_pasos: int,
    tam_heat: int,
    semilla_base: int,
    semilla_exportacion: int,
    huella_ajustes: str,
) -> dict | None:
    """Carga un checkpoint parcial compatible o devuelve None si no lo es.

    Compatible significa misma población (huella sha256), mismos n_heats,
    max_pasos, tam_heat y semillas, mismos ajustes del evaluador (huella
    de motor, pits, pista y clima) y matrices con la forma y el tipo
    esperados. Si el archivo no existe devuelve None en silencio; si
    existe pero es incompatible o está corrupto, avisa por consola y
    devuelve None para que la sonda empiece de cero en lugar de fallar.
    """
    ruta = Path(ruta)
    if not ruta.is_file():
        return None
    try:
        with np.load(ruta) as datos:
            if int(datos["version"]) != VERSION_CHECKPOINT_SONDA:
                raise ValueError(
                    f"versión de checkpoint {datos['version']}, "
                    f"se esperaba {VERSION_CHECKPOINT_SONDA}")
            if str(datos["huella_ajustes"]) != huella_ajustes:
                raise ValueError(
                    "los ajustes del evaluador no coinciden con los del checkpoint")
            if str(datos["huella_poblacion"]) != _huella_poblacion(poblacion):
                raise ValueError("la población no coincide con la del checkpoint")
            parametros = {
                "n_heats": n_heats, "max_pasos": max_pasos, "tam_heat": tam_heat,
                "semilla_base": semilla_base,
                "semilla_exportacion": semilla_exportacion,
            }
            for nombre, esperado in parametros.items():
                if int(datos[nombre]) != esperado:
                    raise ValueError(
                        f"{nombre}={datos[nombre]}, se esperaba {esperado}")
            repeticiones = int(datos["repeticiones_completadas"])
            if not 0 <= repeticiones <= n_heats:
                raise ValueError(
                    f"repeticiones_completadas={repeticiones} fuera de rango")
            n = len(poblacion)
            matrices = {
                "aptitudes": (np.float64, (n_heats, n)),
                "vueltas": (np.int64, (n_heats, n)),
                "adelantamientos": (np.int64, (n_heats, n)),
                "choques": (np.int64, (n_heats, n)),
            }
            estado = {"repeticiones_completadas": repeticiones}
            for nombre, (tipo, forma) in matrices.items():
                arreglo = datos[nombre]
                if arreglo.dtype != tipo or arreglo.shape != forma:
                    raise ValueError(
                        f"{nombre} con dtype {arreglo.dtype} y forma "
                        f"{arreglo.shape}, se esperaban {tipo} y {forma}")
                estado[nombre] = np.array(arreglo)
            semillas = datos["semillas"]
            esperadas = [[semilla_base, semilla_exportacion, r]
                         for r in range(n_heats)]
            if semillas.shape != (n_heats, 3) or semillas.dtype != np.int64:
                raise ValueError("semillas con forma o tipo inesperados")
            if semillas[:repeticiones].tolist() != esperadas[:repeticiones]:
                raise ValueError("las semillas no coinciden con las esperadas")
            return estado
    except Exception as exc:
        print(f"Aviso: checkpoint de sonda ignorado ({ruta}): {exc}", flush=True)
        return None


def orden_seleccion(
    vueltas_medias: np.ndarray,
    aptitud_media: np.ndarray,
    choques_medios: np.ndarray,
) -> np.ndarray:
    """Devuelve los índices de la población ordenados por la regla de selección v6.

    La regla es lexicográfica, en este orden: más vueltas medias primero;
    a igualdad de vueltas medias, mayor aptitud media; a igualdad de ambas,
    menos choques medios; y si todo empata, menor índice original, para que
    el orden sea total y determinista. Las vueltas mandan porque cada vuelta
    vale ~1095 puntos de aptitud (594.51 m de progreso + 500 de bonus) y un
    adelantamiento solo 25: ordenar solo por aptitud deja que una racha de
    rebases en un heat corto tape una vuelta entera de diferencia. Los
    choques solo desempatan: su peso en puntos ya está en la aptitud
    (coef_d por choque) y aquí no se redefine. Las entradas deben ser
    arreglos 1-D finitos: escalares, arreglos 2-D, NaN o infinitos se
    rechazan con ValueError en lugar de ordenar mal o fallar dentro de
    `lexsort`.
    """
    vueltas_medias = np.asarray(vueltas_medias, dtype=np.float64)
    aptitud_media = np.asarray(aptitud_media, dtype=np.float64)
    choques_medios = np.asarray(choques_medios, dtype=np.float64)
    for nombre, medias in (
        ("vueltas_medias", vueltas_medias),
        ("aptitud_media", aptitud_media),
        ("choques_medios", choques_medios),
    ):
        if medias.ndim != 1:
            raise ValueError(
                f"{nombre} debe ser un arreglo 1-D, no de {medias.ndim} dimensiones.")
        if not np.isfinite(medias).all():
            raise ValueError(f"{nombre} no puede contener NaN ni infinitos.")
    if not (len(vueltas_medias) == len(aptitud_media) == len(choques_medios)):
        raise ValueError("Las medias de vueltas, aptitud y choques deben tener igual longitud.")
    indices = np.arange(len(vueltas_medias))
    return np.lexsort((indices, choques_medios, -aptitud_media, -vueltas_medias))


@dataclass
class ResultadoSonda:
    """Resultado completo de una sonda de selección v6, en orden original.

    Las matrices por heat tienen forma ``(n_heats, n_genomas)`` y las medias
    forma ``(n_genomas,)``. ``orden`` lista los índices de mejor a peor según
    la regla de selección v6. ``es_finalista`` marca a quien completó al
    menos una vuelta en cada heat: nunca se quedó en cero por choque contra
    el muro o estancamiento al arrancar. ``semillas`` guarda la entropía de
    cada repetición para repetir la sonda bit a bit.
    """

    aptitudes: np.ndarray
    vueltas: np.ndarray
    adelantamientos: np.ndarray
    choques: np.ndarray
    aptitud_media: np.ndarray
    vueltas_medias: np.ndarray
    adelantamientos_medios: np.ndarray
    choques_medios: np.ndarray
    vueltas_minimas: np.ndarray
    es_finalista: np.ndarray
    orden: np.ndarray
    n_heats: int = SONDA_V6_N_HEATS
    max_pasos: int = SONDA_V6_MAX_PASOS
    tam_heat: int = SONDA_V6_TAM_HEAT
    semillas: list = field(default_factory=list)


def sondear_seleccion(
    poblacion: np.ndarray,
    *,
    n_heats: int = SONDA_V6_N_HEATS,
    max_pasos: int | None = None,
    tam_heat: int | None = None,
    semilla_base: int = SONDA_V6_SEMILLA_BASE,
    semilla_exportacion: int = SONDA_V6_SEMILLA_EXPORTACION,
    hiperparametros: Hiperparametros | HiperparametrosEngine | None = None,
    checkpoint: str | Path | None = None,
    verbose: bool = True,
    **ajustes_heat,
) -> ResultadoSonda:
    """Sondea la población en n_heats heats largos y devuelve su selección v6.

    Cada repetición permuta la población con ``SeedSequence([semilla_base,
    semilla_exportacion, repeticion])``, así que las particiones son
    distintas entre repeticiones pero fijas entre llamadas: la misma sonda
    da el mismo resultado bit a bit, también al reanudar desde un
    checkpoint, porque cada repetición es independiente de las anteriores.
    Cada genoma corre una vez por repetición, con colisiones, pits activos
    y 120 kg, como el currículo. Los coeficientes a/b/c/d, el bonus por
    vuelta, el stall y el ancho oculto se toman de hiperparametros (por
    defecto, ENGINE_DEFECTO); con un Hiperparametros completo, la
    estrategia de pits y la sesión (.sesion.pista, .sesion.tam_heat y
    .sesion.max_pasos) también son valores por defecto, y los ajustes
    explícitos (max_pasos, tam_heat y ajustes_heat) los sobrescriben.

    Args:
        poblacion: Genomas v4 de 98 parámetros, una fila por genoma.
        n_heats: Repeticiones por genoma; 3 por defecto en v6.
        max_pasos: Pasos por heat; None usa .sesion.max_pasos si hay un
            Hiperparametros con ese valor, y si no 18000 (~300 s, unas 7
            vueltas).
        tam_heat: Autos por heat; None usa .sesion.tam_heat si hay un
            Hiperparametros, y si no 20, como la etapa C.
        semilla_base: Primera componente de la semilla de cada repetición.
        semilla_exportacion: Segunda componente; 999 hereda la de la v5.
        Ambas semillas deben ser enteros no negativos; cualquier otro valor
        se rechaza con ValueError antes de evaluar nada.
        hiperparametros: Configuración completa o solo motor; None usa el defecto.
        checkpoint: Ruta del archivo npz donde guardar el avance tras cada
            repetición completada y desde donde reanudar si ya existe y es
            compatible (misma población, mismos parámetros de repetición y
            mismos ajustes del evaluador). None no guarda nada parcial.
        verbose: Si es True, imprime una línea por repetición y por heat
            con su tiempo; los avisos de checkpoint incompatible se imprimen
            siempre.
        ajustes_heat: Opciones extra del evaluador (pista, clave_clima, pits).
            Sobrescriben los valores por defecto que aporta hiperparametros.

    Returns:
        ResultadoSonda con las matrices por heat, las medias, el orden de
        selección v6 y el marcador de finalista de sonda.
    """
    motor = _motor_de(hiperparametros)
    defectos = _defectos_heat(hiperparametros)
    if max_pasos is None:
        max_pasos = defectos.get("max_pasos", SONDA_V6_MAX_PASOS)
    if tam_heat is None:
        tam_heat = defectos.get("tam_heat", SONDA_V6_TAM_HEAT)
    # max_pasos y tam_heat se pasan explícitos al evaluador: fuera de
    # defectos para no duplicarlos en la llamada.
    defectos.pop("max_pasos", None)
    defectos.pop("tam_heat", None)
    if type(n_heats) is not int or n_heats < 1:
        raise ValueError("n_heats debe ser un entero positivo.")
    if type(max_pasos) is not int or max_pasos < 1:
        raise ValueError("max_pasos debe ser un entero positivo.")
    if type(tam_heat) is not int or tam_heat < 1:
        raise ValueError("tam_heat debe ser un entero positivo.")
    if type(semilla_base) is not int or semilla_base < 0:
        raise ValueError("semilla_base debe ser un entero no negativo.")
    if type(semilla_exportacion) is not int or semilla_exportacion < 0:
        raise ValueError("semilla_exportacion debe ser un entero no negativo.")
    poblacion = np.asarray(poblacion, dtype=np.float64)
    if poblacion.ndim != 2 or not len(poblacion) or not np.isfinite(poblacion).all():
        raise ValueError("Se requiere una población finita y no vacía.")
    ajustes = {**defectos, **ajustes_heat}
    huella_ajustes = _huella_ajustes(motor, ajustes)
    n = len(poblacion)
    semillas = [[semilla_base, semilla_exportacion, r] for r in range(n_heats)]
    aptitudes = np.zeros((n_heats, n), dtype=np.float64)
    vueltas = np.zeros((n_heats, n), dtype=np.int64)
    adelantamientos = np.zeros((n_heats, n), dtype=np.int64)
    choques = np.zeros((n_heats, n), dtype=np.int64)
    inicio = 0
    if checkpoint is not None:
        estado = _cargar_checkpoint_sonda(
            checkpoint, poblacion=poblacion, n_heats=n_heats,
            max_pasos=max_pasos, tam_heat=tam_heat, semilla_base=semilla_base,
            semilla_exportacion=semilla_exportacion,
            huella_ajustes=huella_ajustes)
        if estado is not None:
            inicio = estado["repeticiones_completadas"]
            aptitudes = estado["aptitudes"]
            vueltas = estado["vueltas"]
            adelantamientos = estado["adelantamientos"]
            choques = estado["choques"]
            if verbose and inicio:
                if inicio >= n_heats:
                    print(
                        f"Sonda v6: checkpoint completo "
                        f"({inicio}/{n_heats} repeticiones), "
                        f"no se reevalúa nada.", flush=True)
                else:
                    print(
                        f"Sonda v6: checkpoint con {inicio}/{n_heats} "
                        f"repeticiones completadas, se reanuda en la "
                        f"repetición {inicio + 1}.", flush=True)
    inicio_tiempo = time.perf_counter()
    for repeticion in range(inicio, n_heats):
        semilla = np.random.SeedSequence([semilla_base, semilla_exportacion, repeticion])
        if verbose:
            print(
                f"Sonda v6 repetición {repeticion + 1}/{n_heats}: "
                f"heats de hasta {tam_heat} autos, {max_pasos} pasos.",
                flush=True)

            def _progreso_heat(numero, total, segundos, repeticion=repeticion):
                """Imprime el tiempo de un heat de esta repetición."""
                print(
                    f"Sonda v6 repetición {repeticion + 1}/{n_heats}: "
                    f"heat {numero}/{total} en {segundos:.1f} s.",
                    flush=True)

            ajustes["progreso_heat"] = _progreso_heat
        t0 = time.perf_counter()
        aptitudes[repeticion] = evaluar_poblacion_heats(
            poblacion, semilla_generacion=semilla, colisiones=True,
            max_pasos=max_pasos, tam_heat=tam_heat,
            vueltas=vueltas[repeticion], adelantamientos=adelantamientos[repeticion],
            choques=choques[repeticion],
            coef_a=motor.coef_a, coef_b=motor.coef_b, coef_c=motor.coef_c,
            coef_d=motor.coef_d, bonus_vuelta=motor.bonus_vuelta,
            n_oculta=motor.n_oculta, stall_pasos=motor.stall_pasos,
            stall_avance_min=motor.stall_avance_min, **ajustes,
        )
        if checkpoint is not None:
            _guardar_checkpoint_sonda(
                checkpoint, poblacion=poblacion, n_heats=n_heats,
                max_pasos=max_pasos, tam_heat=tam_heat,
                semilla_base=semilla_base,
                semilla_exportacion=semilla_exportacion,
                huella_ajustes=huella_ajustes,
                aptitudes=aptitudes, vueltas=vueltas,
                adelantamientos=adelantamientos, choques=choques,
                semillas=semillas,
                repeticiones_completadas=repeticion + 1)
        if verbose:
            print(
                f"Sonda v6 repetición {repeticion + 1}/{n_heats} completada "
                f"en {time.perf_counter() - t0:.1f} s "
                f"(acumulado {time.perf_counter() - inicio_tiempo:.1f} s).",
                flush=True)
    vueltas_medias = vueltas.mean(axis=0)
    aptitud_media = aptitudes.mean(axis=0)
    adelantamientos_medios = adelantamientos.mean(axis=0)
    choques_medios = choques.mean(axis=0)
    vueltas_minimas = vueltas.min(axis=0)
    es_finalista = vueltas_minimas >= 1
    orden = orden_seleccion(vueltas_medias, aptitud_media, choques_medios)
    return ResultadoSonda(
        aptitudes=aptitudes, vueltas=vueltas, adelantamientos=adelantamientos,
        choques=choques, aptitud_media=aptitud_media, vueltas_medias=vueltas_medias,
        adelantamientos_medios=adelantamientos_medios, choques_medios=choques_medios,
        vueltas_minimas=vueltas_minimas, es_finalista=es_finalista, orden=orden,
        n_heats=n_heats, max_pasos=max_pasos, tam_heat=tam_heat, semillas=semillas,
    )
