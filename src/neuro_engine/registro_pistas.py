"""Registro único de las 24 pistas de F1 (calendario 2026) para neuro-engine.

Fusiona los tres lotes (``pistas_f1_a``, ``pistas_f1_b`` y
``pistas_f1_c``: 23 pistas nuevas) con la Mónaco ya existente en
``.pista`` y expone el cargador :func:`pista_por_nombre` y la lista de
metadatos :data:`LISTA_PISTAS`.

Convenciones (las mismas de los tres lotes y de ``pista_monaco``):

- Escala común ``ESCALA = 0.17816``: ``longitud_sim = longitud_real_m *
  ESCALA`` (~1:5,6). Las longitudes medidas de los trazados construidos
  difieren de ese nominal como mucho un 0,21 % (lote C, sin reescalado
  final exacto; lotes A y B, <= 0,02 %).
- Recorrido horario (+Y arriba), salida en ``(0, 0)``, semiancho por
  defecto 5,0 m, cierre exacto por sistema 2x2. Son APROXIMACIONES, no
  trazo GPS.
- Cada constructor devuelve una :class:`Pista` con el atributo
  ``curvas_<clave>`` (guiones convertidos a ``_``), tupla de ``(nombre,
  s)`` con tantas entradas como curvas declara el registro.

Formato de carrera (decidido 2026-11-30 02:14):

- ``formato="corto"``: 10 vueltas (``VUELTAS_CORTO``), para vídeos.
- ``formato="real"``: las vueltas F1 de cada pista (~305 km; Mónaco es
  la excepción histórica, 78 vueltas y 260,3 km).

Clima (2026-11-30): cada entrada de :data:`LISTA_PISTAS` y cada pista
devuelta por :func:`pista_por_nombre` lleva su campo ``clima`` con los
parámetros climáticos de esa pista (módulo ``clima_pistas``,
``CLIMA_PISTAS``). Si ese módulo aún no está presente, ``clima`` es
``None`` y :data:`CLIMA_DISPONIBLE` es ``False``: el punto de fusión
queda preparado y no bloquea el resto. Solo parámetros: la física del
clima (factor mu por precipitación, ruido en sensores) y la
paralelización (prange + nogil en Numba) van en el paquete siguiente.
"""

from __future__ import annotations

import unicodedata

from .pista import Pista, pista_monaco
from .pistas_f1_a import REGISTRO_PISTAS as _REGISTRO_A
from .pistas_f1_a import VUELTAS_CORTO as _CORTO_A
from .pistas_f1_b import REGISTRO_PISTAS as _REGISTRO_B
from .pistas_f1_b import VUELTAS_CORTO as _CORTO_B
from .pistas_f1_c import REGISTRO_PISTAS as _REGISTRO_C
from .pistas_f1_c import VUELTAS_CORTO as _CORTO_C

ESCALA: float = 0.17816
"""Escala común: longitud_sim = longitud_real_m * ESCALA."""

VUELTAS_CORTO: int = 10
"""Vueltas del formato corto para vídeos (constante global, no por pista)."""

assert _CORTO_A == _CORTO_B == _CORTO_C == VUELTAS_CORTO

# Orden del calendario 2026 (Mónaco es la 7.ª carrera, entre Miami y
# Canadá; Madrid sustituye a Imola, que sale del calendario en 2026).
ORDEN_CALENDARIO: tuple[str, ...] = (
    "australia",
    "china",
    "japon",
    "barein",
    "arabia",
    "miami",
    "monaco",
    "canada",
    "espana",
    "austria",
    "gran-bretana",
    "belgica",
    "hungria",
    "paises-bajos",
    "italia",
    "madrid",
    "azerbaiyan",
    "singapur",
    "estados-unidos",
    "mexico",
    "brasil",
    "las-vegas",
    "catar",
    "abu-dabi",
)

# Mónaco: la real tiene 19 curvas; el modelo las agrupa en 14 hitos
# (curvas_monaco, que incluye la recta principal y el túnel como hitos
# de referencia). La distancia de carrera es la excepción histórica:
# 78 vueltas x 3337 m = 260,3 km, no ~305 km.
_REGISTRO_MONACO: dict[str, object] = {
    "nombre": "Circuit de Monaco",
    "pais": "Mónaco",
    "longitud_real_m": 3337,
    "curvas": 14,
    "vueltas": 78,
    "constructor": pista_monaco,
}

_FUSION: dict[str, dict[str, object]] = {}
_FUSION.update(_REGISTRO_A)
_FUSION.update(_REGISTRO_B)
_FUSION.update(_REGISTRO_C)
_FUSION["monaco"] = _REGISTRO_MONACO

assert set(_FUSION) == set(ORDEN_CALENDARIO), (
    f"claves fusionadas {sorted(set(_FUSION))} != calendario "
    f"{sorted(set(ORDEN_CALENDARIO))}"
)

REGISTRO_PISTAS: dict[str, dict[str, object]] = {
    clave: _FUSION[clave] for clave in ORDEN_CALENDARIO
}
"""Metadatos por clave: nombre, país, longitud_real_m, curvas, vueltas
(formato real F1) y constructor. Mismo formato que los REGISTRO_PISTAS
de los tres lotes, más Mónaco."""


def _normalizar(texto: str) -> str:
    """Minúsculas sin acentos ni separadores, para comparar nombres."""
    sin_acentos = "".join(
        c
        for c in unicodedata.normalize("NFKD", texto)
        if not unicodedata.combining(c)
    )
    return "".join(c for c in sin_acentos.lower() if c.isalnum())


# Alias por nombre de circuito (además de la clave y del nombre
# oficial). El país NO es alias: es ambiguo (España = Barcelona y
# Madrid; Estados Unidos = Miami, COTA y Las Vegas).
_ALIAS: dict[str, str] = {
    "albertpark": "australia",
    "shanghai": "china",
    "suzuka": "japon",
    "sakhir": "barein",
    "yeda": "arabia",
    "jeddah": "arabia",
    "miamigp": "miami",
    "monaco": "monaco",
    "montecarlo": "monaco",
    "montreal": "canada",
    "barcelona": "espana",
    "catalunya": "espana",
    "redbullring": "austria",
    "silverstone": "gran-bretana",
    "spa": "belgica",
    "spafrancorchamps": "belgica",
    "hungaroring": "hungria",
    "zandvoort": "paises-bajos",
    "monza": "italia",
    "madring": "madrid",
    "baku": "azerbaiyan",
    "marinabay": "singapur",
    "cota": "estados-unidos",
    "circuitoftheamericas": "estados-unidos",
    "austin": "estados-unidos",
    "hermanosrodriguez": "mexico",
    "interlagos": "brasil",
    "lasvegasstrip": "las-vegas",
    "lusail": "catar",
    "yasmarina": "abu-dabi",
}

for _clave, _reg in REGISTRO_PISTAS.items():
    _ALIAS.setdefault(_normalizar(_clave), _clave)
    _ALIAS.setdefault(_normalizar(str(_reg["nombre"])), _clave)


def normalizar_clave(valor: str) -> str:
    """Resuelve nombre, clave o alias a la clave canónica de la pista.

    Acepta la clave (``"gran-bretana"``), el nombre oficial (``"Suzuka"``,
    ``"Circuit de Monaco"``) y los alias de circuito (``"Silverstone"``,
    ``"Spa"``, ``"Madring"``, ``"COTA"``, ``"Interlagos"``...),
    insensible a mayúsculas, acentos, espacios y guiones.

    Raises:
        ValueError: Si el valor no corresponde a ninguna pista conocida.
    """
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"Pista no reconocida: {valor!r}.")
    clave = _ALIAS.get(_normalizar(valor))
    if clave is None:
        raise ValueError(
            f"Pista no reconocida: {valor!r}. Pistas: "
            + ", ".join(ORDEN_CALENDARIO)
            + "."
        )
    return clave


def vueltas_para(clave: str, formato: str = "real") -> int:
    """Vueltas de carrera de una pista según el formato.

    Args:
        clave: Clave, nombre o alias de la pista.
        formato: ``"corto"`` (10 vueltas) o ``"real"`` (vueltas F1).

    Raises:
        ValueError: Si la pista o el formato no se reconocen.
    """
    clave = normalizar_clave(clave)
    if formato == "corto":
        return VUELTAS_CORTO
    if formato == "real":
        return int(REGISTRO_PISTAS[clave]["vueltas"])  # type: ignore[arg-type]
    raise ValueError(
        f"Formato no reconocido: {formato!r} (usa 'corto' o 'real')."
    )


def clima_para(clave: str) -> dict | None:
    """Parámetros climáticos de una pista, o ``None`` si el módulo de
    clima (``clima_pistas.CLIMA_PISTAS``) aún no está presente.

    Punto de fusión con el paquete de clima: solo se devuelven los
    parámetros tal cual los define cada pista (copia superficial);
    la física del clima no vive aquí.
    """
    clave = normalizar_clave(clave)
    try:
        from .clima_pistas import CLIMA_PISTAS
    except ImportError:
        return None
    datos = CLIMA_PISTAS.get(clave)
    if datos is None:
        return None
    return dict(datos)


try:
    from .clima_pistas import CLIMA_PISTAS as _CLIMA_PISTAS

    CLIMA_DISPONIBLE: bool = bool(_CLIMA_PISTAS)
except ImportError:
    _CLIMA_PISTAS = {}
    CLIMA_DISPONIBLE = False
"""``True`` cuando el módulo ``clima_pistas`` está presente y trae datos."""


def listar_pistas() -> list[dict[str, object]]:
    """Metadatos de las 24 pistas en orden de calendario.

    Cada entrada trae ``clave``, ``nombre``, ``pais``,
    ``longitud_real_m``, ``longitud_sim_m`` (nominal: real x ESCALA),
    ``curvas``, ``vueltas`` (formato real), ``vueltas_corto`` y
    ``clima`` (parámetros climáticos o ``None`` si el módulo de clima
    aún no está presente).
    """
    lista: list[dict[str, object]] = []
    for clave in ORDEN_CALENDARIO:
        reg = REGISTRO_PISTAS[clave]
        lista.append(
            {
                "clave": clave,
                "nombre": reg["nombre"],
                "pais": reg["pais"],
                "longitud_real_m": reg["longitud_real_m"],
                "longitud_sim_m": float(reg["longitud_real_m"]) * ESCALA,  # type: ignore[arg-type]
                "curvas": reg["curvas"],
                "vueltas": reg["vueltas"],
                "vueltas_corto": VUELTAS_CORTO,
                "clima": clima_para(clave),
            }
        )
    return lista


LISTA_PISTAS: list[dict[str, object]] = listar_pistas()
"""Metadatos de las 24 pistas (ver :func:`listar_pistas`)."""


def pista_por_nombre(
    valor: str | None = None,
    formato: str = "real",
    semiancho: float = 5.0,
) -> Pista:
    """Construye una pista por clave, nombre o alias.

    Args:
        valor: Clave (``"spa"``), nombre (``"Suzuka"``) o alias
            (``"Silverstone"``). ``None``, ``""`` o ``"defecto"``
            devuelven Mónaco, la pista por defecto.
        formato: ``"real"`` (vueltas F1) o ``"corto"`` (10 vueltas).
        semiancho: Semiancho de la pista en metros (por defecto 5,0).

    Returns:
        La :class:`Pista` construida, con los atributos
        ``clave_pista``, ``nombre_pista``, ``pais_pista``,
        ``vueltas_carrera``, ``formato_carrera`` y ``clima``.

    Raises:
        ValueError: Si la pista o el formato no se reconocen.
    """
    if valor is None or (isinstance(valor, str) and valor.strip() in ("", "defecto")):
        clave = "monaco"
    else:
        clave = normalizar_clave(str(valor))
    vueltas = vueltas_para(clave, formato)
    constructor = REGISTRO_PISTAS[clave]["constructor"]  # type: ignore[operator]
    pista = constructor(semiancho=semiancho)  # type: ignore[operator]
    pista.clave_pista = clave  # type: ignore[attr-defined]
    pista.nombre_pista = REGISTRO_PISTAS[clave]["nombre"]  # type: ignore[attr-defined]
    pista.pais_pista = REGISTRO_PISTAS[clave]["pais"]  # type: ignore[attr-defined]
    pista.vueltas_carrera = vueltas  # type: ignore[attr-defined]
    pista.formato_carrera = formato  # type: ignore[attr-defined]
    pista.clima = clima_para(clave)  # type: ignore[attr-defined]
    return pista


__all__ = [
    "CLIMA_DISPONIBLE",
    "ESCALA",
    "LISTA_PISTAS",
    "ORDEN_CALENDARIO",
    "REGISTRO_PISTAS",
    "VUELTAS_CORTO",
    "clima_para",
    "listar_pistas",
    "normalizar_clave",
    "pista_por_nombre",
    "vueltas_para",
]
