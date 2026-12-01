"""Algoritmo genético asexual determinista con elitismo, torneo y checkpoints."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import numpy as np

_CLAVE_ESTADO_RNG: str = "rng_state"


@dataclass
class ConfigEvolucion:
    """Parámetros de configuración para el algoritmo genético asexual."""

    tam_poblacion: int = 200
    n_elites: int = 4
    torneo_k: int = 4
    p_mut: float = 0.35
    sigma_ini: float = 0.25
    sigma_fin: float = 0.05
    decaimiento: str = "lineal"
    n_exploradores: int = 2
    sigma_explorador: float = 0.5
    escala_ini: float = 0.7

    def __post_init__(self) -> None:
        """Valida las invariantes básicas de la configuración."""
        if self.n_elites < 0 or self.n_exploradores < 0:
            raise ValueError("n_elites y n_exploradores no pueden ser negativos.")
        if self.tam_poblacion <= self.n_elites + self.n_exploradores:
            raise ValueError(
                "tam_poblacion debe ser estrictamente mayor que "
                "n_elites + n_exploradores."
            )
        if not (0.0 < self.p_mut <= 1.0):
            raise ValueError("p_mut debe estar en el intervalo (0, 1].")
        if (
            self.sigma_ini <= 0.0
            or self.sigma_fin <= 0.0
            or self.sigma_explorador <= 0.0
        ):
            raise ValueError(
                "sigma_ini, sigma_fin y sigma_explorador deben ser positivos."
            )
        if self.torneo_k < 1:
            raise ValueError("torneo_k debe ser al menos 1.")
        if self.decaimiento not in {"lineal", "exponencial"}:
            raise ValueError(
                f"Decaimiento desconocido: {self.decaimiento!r}. "
                "Valores válidos: 'lineal', 'exponencial'."
            )
        if self.sigma_ini < self.sigma_fin:
            raise ValueError(
                "sigma_ini debe ser mayor o igual que sigma_fin "
                f"({self.sigma_ini} < {self.sigma_fin})."
            )


def sigma_en(
    generacion: int,
    total_generaciones: int,
    cfg: ConfigEvolucion,
) -> float:
    """Calcula la desviación estándar de mutación para una generación dada.

    Args:
        generacion: Índice de la generación actual (base 0).
        total_generaciones: Número total de generaciones planeadas.
        cfg: Configuración evolutiva.

    Returns:
        Valor de ``sigma`` correspondiente a la generación indicada.

    Raises:
        ValueError: Si ``cfg.decaimiento`` no es ``"lineal"`` ni ``"exponencial"``.
    """
    if cfg.decaimiento not in ("lineal", "exponencial"):
        raise ValueError(
            f"Decaimiento desconocido: {cfg.decaimiento!r}. "
            "Valores válidos: 'lineal', 'exponencial'."
        )

    if total_generaciones <= 1:
        return float(cfg.sigma_ini)

    progreso = generacion / (total_generaciones - 1)
    progreso = min(max(progreso, 0.0), 1.0)

    if cfg.decaimiento == "lineal":
        return float(cfg.sigma_ini + progreso * (cfg.sigma_fin - cfg.sigma_ini))

    razon_total = cfg.sigma_fin / cfg.sigma_ini
    return float(cfg.sigma_ini * (razon_total**progreso))


def inicializar_poblacion(
    rng: np.random.Generator,
    tam_poblacion: int,
    n_parametros: int,
    escala: float = 0.7,
) -> np.ndarray:
    """Genera una población inicial muestreada de una normal N(0, escala).

    Args:
        rng: Generador de números aleatorios de NumPy.
        tam_poblacion: Cantidad de individuos en la población.
        n_parametros: Longitud de cada genoma.
        escala: Desviación estándar de la distribución normal inicial.

    Returns:
        Arreglo 2D ``float64`` de forma ``(tam_poblacion, n_parametros)``.
    """
    return rng.normal(0.0, escala, size=(tam_poblacion, n_parametros))


def seleccionar_padre(
    poblacion: np.ndarray,
    aptitudes: np.ndarray,
    rng: np.random.Generator,
    torneo_k: int,
) -> np.ndarray:
    """Selecciona un padre mediante torneo sin reemplazo y desempate determinista.

    Elige ``torneo_k`` índices distintos al azar y devuelve una copia del genoma
    con mayor aptitud. Ante empates exactos gana el individuo de menor índice.

    Args:
        poblacion: Arreglo 2D de genomas con forma ``(n, n_parametros)``.
        aptitudes: Arreglo 1D de aptitudes con longitud ``n``.
        rng: Generador de números aleatorios de NumPy.
        torneo_k: Cantidad de competidores en el torneo.

    Returns:
        Copia 1D del genoma ganador.
    """
    n = poblacion.shape[0]
    k = min(torneo_k, n)
    candidatos = np.sort(rng.choice(n, size=k, replace=False))
    apt_arr = np.asarray(aptitudes, dtype=np.float64)
    # Al estar candidatos ordenados ascendentemente, argmax resuelve empates
    # eligiendo el de menor índice original de forma determinista.
    pos_ganador = int(np.argmax(apt_arr[candidatos]))
    idx_ganador = int(candidatos[pos_ganador])
    return np.array(poblacion[idx_ganador], dtype=np.float64, copy=True)


def mutar(
    genoma: np.ndarray,
    rng: np.random.Generator,
    p_mut: float,
    sigma: float,
) -> np.ndarray:
    """Devuelve una copia mutada del genoma sumando ruido gaussiano por gen.

    Cada gen muta independientemente con probabilidad ``p_mut`` sumando un
    desplazamiento muestreado de ``N(0, sigma)``.

    Args:
        genoma: Arreglo 1D con el genoma padre.
        rng: Generador de números aleatorios de NumPy.
        p_mut: Probabilidad de mutación por gen.
        sigma: Desviación estándar del ruido gaussiano.

    Returns:
        Nuevo arreglo 1D ``float64`` con el genoma mutado.
    """
    hijo = np.array(genoma, dtype=np.float64, copy=True)
    mascara = rng.random(hijo.shape) < p_mut
    n_mut = int(np.sum(mascara))
    if n_mut > 0:
        hijo[mascara] += rng.normal(0.0, sigma, size=n_mut)
    return hijo


def siguiente_generacion(
    poblacion: np.ndarray,
    aptitudes: np.ndarray,
    rng: np.random.Generator,
    cfg: ConfigEvolucion,
    generacion: int,
    total_generaciones: int,
) -> np.ndarray:
    """Construye la siguiente generación mediante elitismo, exploradores y torneo.

    Ordena por aptitud descendente de manera estable, conserva intactos los
    ``n_elites`` mejores, genera ``n_exploradores`` descendientes con
    ``sigma_explorador`` y completa el resto usando ``sigma_en(...)``.

    Args:
        poblacion: Población actual de forma ``(n, n_parametros)``.
        aptitudes: Aptitud evaluada para cada individuo de la población.
        rng: Generador de números aleatorios de NumPy.
        cfg: Configuración evolutiva.
        generacion: Índice de la generación actual (base 0).
        total_generaciones: Número total de generaciones.

    Returns:
        Nuevo arreglo 2D ``float64`` con la misma forma que ``poblacion``.
    """
    apt_arr = np.asarray(aptitudes, dtype=np.float64)
    orden = np.argsort(-apt_arr, kind="stable")

    n_pob = poblacion.shape[0]
    nueva = np.empty(poblacion.shape, dtype=np.float64)

    for i in range(cfg.n_elites):
        nueva[i] = poblacion[orden[i]]

    fin_exploradores = cfg.n_elites + cfg.n_exploradores
    for i in range(cfg.n_elites, fin_exploradores):
        padre = seleccionar_padre(poblacion, apt_arr, rng, cfg.torneo_k)
        nueva[i] = mutar(padre, rng, cfg.p_mut, cfg.sigma_explorador)

    sigma_actual = sigma_en(generacion, total_generaciones, cfg)
    for i in range(fin_exploradores, n_pob):
        padre = seleccionar_padre(poblacion, apt_arr, rng, cfg.torneo_k)
        nueva[i] = mutar(padre, rng, cfg.p_mut, sigma_actual)

    return nueva


def estadisticas_generacion(aptitudes: np.ndarray) -> dict[str, float]:
    """Calcula estadísticas descriptivas de las aptitudes de una generación.

    Args:
        aptitudes: Arreglo 1D de aptitudes.

    Returns:
        Diccionario con claves ``max``, ``media``, ``mediana``, ``min`` y
        ``desviacion`` como flotantes nativos de Python.
    """
    arr = np.asarray(aptitudes, dtype=np.float64)
    return {
        "max": float(np.max(arr)),
        "media": float(np.mean(arr)),
        "mediana": float(np.median(arr)),
        "min": float(np.min(arr)),
        "desviacion": float(np.std(arr)),
    }


def _a_json_compatible(obj: Any) -> Any:
    """Convierte recursivamente estructuras con tipos de NumPy a tipos JSON."""
    if isinstance(obj, dict):
        return {str(k): _a_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_a_json_compatible(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _a_json_compatible(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def guardar_checkpoint(
    ruta_base: str | Path,
    poblacion: np.ndarray,
    generacion: int,
    rng: np.random.Generator,
    meta: dict[str, Any] | None = None,
    config: ConfigEvolucion | None = None,
    total_generaciones: int | None = None,
    max_pasos: int | None = None,
) -> None:
    """Guarda el estado completo de una corrida evolutiva de forma atómica.

    Crea ``<ruta_base>.npz`` con la población y el número de generación, y
    ``<ruta_base>.json`` con los metadatos, la generación, la configuración
    evolutiva opcional y el estado serializado del generador de números
    aleatorios. Ambos archivos se escriben primero a ficheros temporales en el
    mismo directorio y se mueven atómicamente con ``os.replace()``.

    Args:
        ruta_base: Ruta base sin extensión para los archivos de checkpoint.
        poblacion: Arreglo 2D de la población actual.
        generacion: Número de generación actual.
        rng: Generador de números aleatorios cuyo estado se preservará.
        meta: Diccionario opcional de metadatos adicionales.
        config: Configuración evolutiva ``ConfigEvolucion`` opcional; se guarda
            bajo ``meta["config_evolucion"]``.
        total_generaciones: Total de generaciones planeadas; se guarda bajo
            ``meta["total_generaciones"]``.
        max_pasos: Límite efectivo de pasos por episodio; se guarda bajo
            ``meta["max_pasos"]``.
    """
    base = str(ruta_base)
    ruta_npz = Path(f"{base}.npz")
    ruta_json = Path(f"{base}.json")

    directorio = ruta_npz.parent
    directorio.mkdir(parents=True, exist_ok=True)

    datos_json: dict[str, Any] = _a_json_compatible(
        dict(meta) if meta is not None else {}
    )
    datos_json["generacion"] = int(generacion)
    if config is not None:
        datos_json["config_evolucion"] = _a_json_compatible(asdict(config))
    if total_generaciones is not None:
        datos_json["total_generaciones"] = int(total_generaciones)
    if max_pasos is not None:
        datos_json["max_pasos"] = int(max_pasos)
    datos_json[_CLAVE_ESTADO_RNG] = _a_json_compatible(rng.bit_generator.state)

    tmp_npz: Path | None = None
    tmp_json: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=directorio,
            prefix=f".{ruta_npz.name}.",
            suffix=".tmp.npz",
            delete=False,
        ) as f_npz:
            tmp_npz = Path(f_npz.name)
            np.savez(
                f_npz,
                poblacion=np.asarray(poblacion, dtype=np.float64),
                generacion=np.int64(generacion),
            )
            f_npz.flush()
            os.fsync(f_npz.fileno())

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directorio,
            prefix=f".{ruta_json.name}.",
            suffix=".tmp.json",
            delete=False,
        ) as f_json:
            tmp_json = Path(f_json.name)
            json.dump(datos_json, f_json, indent=2, ensure_ascii=False)
            f_json.flush()
            os.fsync(f_json.fileno())

        os.replace(tmp_npz, ruta_npz)
        tmp_npz = None
        os.replace(tmp_json, ruta_json)
        tmp_json = None
    finally:
        for tmp in (tmp_npz, tmp_json):
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def cargar_checkpoint(
    ruta_base: str | Path,
) -> tuple[np.ndarray, int, np.random.Generator, dict[str, Any]]:
    """Restaura población, generación, RNG y metadatos desde un checkpoint.

    Args:
        ruta_base: Ruta base sin extensión usada al guardar el checkpoint.

    Returns:
        Tupla ``(poblacion, generacion, rng, meta)``, donde ``rng`` tiene su
        estado interno exactamente restaurado y ``meta`` no incluye la clave
        del estado del RNG.
    """
    base = str(ruta_base)
    ruta_npz = Path(f"{base}.npz")
    ruta_json = Path(f"{base}.json")

    with np.load(ruta_npz) as datos_npz:
        poblacion = np.array(datos_npz["poblacion"], dtype=np.float64, copy=True)
        generacion = int(datos_npz["generacion"])

    with ruta_json.open("r", encoding="utf-8") as archivo:
        datos_json: dict[str, Any] = json.load(archivo)

    estado_rng = datos_json.pop(_CLAVE_ESTADO_RNG)
    rng = np.random.default_rng()
    rng.bit_generator.state = estado_rng

    return poblacion, generacion, rng, datos_json
