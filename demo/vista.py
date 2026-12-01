"""Vista pygame de 3 paneles para la carrera de neuro-autos.

Layout base 1600x900 (todo el layout escala con la resolución elegida):
  (a) Vista principal (x=0..1120 en base): cámara consciente del pelotón
      — acerca el zoom cuando el pelotón va compacto (hasta 16 px/m en
      base) y lo abre hasta encuadrar el bounding box completo de la pista
      (ver ``MARGEN_ENCUADRE_M``) cuando se dispersa, sin que ningún auto
      se salga del encuadre; si el grupo trasero va muy alejado del líder
      aparece además un recuadro "GRUPO TRASERO" con esos autos ampliados.
      Autos con librea por equipo.
  (b) Minimapa como overlay en la esquina superior derecha de la vista
      principal: toda la pista, autos como puntos con el color de su
      librea, líder dorado con anillo y rectángulo dorado = área que
      muestra la cámara.
  (c) Columna derecha: red neuronal del líder (11-6-2 por defecto),
      clasificación top 5 con escudo procedural de cada equipo y HUD.

Resoluciones: 1600x900 (defecto), 1920x1080 y 2560x1440 (óptimo para
grabar con OBS a 1440p60 en el monitor 2K). El factor de escala es
``ancho / 1600`` (``alto / 900`` en vertical; las tres resoluciones son
16:9, así que ambos coinciden).

El sprite del auto es procedural (formas de pygame), pre-renderizado una
vez por librea/número a alta resolución y rotado con rotozoom por frame.
Referencia visual de proporciones (f1-diseno-auto.webp, toma precedencia):
F1 visto desde arriba con librea Reox Lab (vino #80001E, dorado #CCA757,
carbón #131315): alerón delantero vino con puntas doradas, morro largo y
estrecho con filetes dorados, 4 ruedas abiertas negras con filo dorado,
halo dorado, pontones vino con franjas doradas, alerón trasero vino.

Libreas: cada equipo define 4 secciones — ``carroceria`` (principal),
``alerones`` (alerones/nariz), ``acentos`` y ``numero`` (color del
dorsal) — más ``nombre`` y ``siglas`` (para el escudo). Se cargan de
``demo/libreas.json`` (11 equipos de la parrilla F1 2026, solo colores
e iniciales, sin logotipos reales) o de un dict/JSON propio.
"""

import json
import math
from pathlib import Path

import numpy as np
import pygame

from neuro_engine.clima import r_max_efectivo
from neuro_engine.pista import Pista
from neuro_engine.rayos import rayos_sphere_tracing

# ---------------------------------------------------------------------------
# Resolución y layout (base 1600x900; todo escala con el factor elegido)
# ---------------------------------------------------------------------------

ANCHO_BASE = 1600
ALTO_BASE = 900
ANCHO_VISTA_BASE = 1120
ANCHO_PANEL_BASE = ANCHO_BASE - ANCHO_VISTA_BASE

# Valores por defecto (compatibilidad con código que importa estos nombres).
ANCHO = ANCHO_BASE
ALTO = ALTO_BASE
ANCHO_VISTA = ANCHO_VISTA_BASE
ANCHO_PANEL = ANCHO_PANEL_BASE

RESOLUCION_DEFECTO = (ANCHO_BASE, ALTO_BASE)
RESOLUCIONES_SOPORTADAS = [(1600, 900), (1920, 1080), (2560, 1440)]
RESOLUCION_MAXIMA_RECOMENDADA = (2560, 1440)

# Zoom fijo anterior (16.0 px/m: 1120 px / 70 m de pista a lo ancho).
# Solo referencia histórica: el zoom actual es auto-ajustado (ver abajo).
ESCALA_DEFECTO = 16.0

# Margen (en metros, a cada lado del bounding box de la pista) del
# auto-ajuste de escala: la pista llena el panel y ningún auto se sale
# del encuadre. 4 m cubren el medio auto (~3,0 m de semidiagonal) más
# el pequeño rebase de un auto que choca justo fuera del muro.
MARGEN_ENCUADRE_M = 4.0

# Cámara consciente del pelotón (ver Vista.objetivo_camara):
# - ESCALA_MAX_PELOTON: zoom máximo (px/m en base) con el pelotón compacto;
#   es el zoom fijo anterior (1120 px / 70 m de pista a lo ancho).
# - MARGEN_PELOTON_M: margen en metros alrededor del bounding box del pelotón.
# - GAP_GRUPO_TRASERO_M: un auto es "grupo trasero" si su progreso va más de
#   estos metros por detrás del líder.
# - UMBRAL_ZOOM_GRUPO: el recuadro del grupo trasero solo se muestra cuando
#   el zoom tuvo que abrirse por debajo de esta fracción del zoom máximo
#   (con el pelotón compacto los autos ya se ven grandes y no hace falta).
ESCALA_MAX_PELOTON = 16.0
MARGEN_PELOTON_M = 4.0
GAP_GRUPO_TRASERO_M = 40.0
UMBRAL_ZOOM_GRUPO = 0.9

VINO = (128, 0, 30)
DORADO = (204, 167, 87)
CARBON = (19, 19, 21)
FONDO = (14, 16, 20)
PANEL_FONDO = (23, 24, 29)
ASFALTO = (43, 46, 52)
MURO = (198, 201, 206)
LINEA_CENTRAL = (210, 210, 205)
TEXTO = (232, 232, 228)
TEXTO_TENUE = (150, 152, 158)
AZUL_NEG = (96, 140, 235)
VIENTO_CIAN = (55, 200, 217)

# Colores de acento distintos por auto (el líder lleva anillo dorado aparte).
# Solo se usan cuando no hay librea para el auto (respaldo legacy).
ACENTOS = [
    (204, 167, 87),   # dorado (auto 1)
    (235, 235, 235),  # blanco
    (55, 200, 217),   # cian
    (232, 130, 30),   # naranja
    (55, 214, 122),   # verde
    (217, 55, 200),   # magenta
    (74, 125, 224),   # azul
    (224, 58, 58),    # rojo
    (154, 95, 214),   # violeta
    (168, 217, 55),   # lima
    (232, 122, 168),  # rosa
    (42, 184, 160),   # turquesa
]

ETIQUETAS_ENTRADA = ["R-85°", "R-50°", "R-22°", "R 0°", "R+22°", "R+50°", "R+85°", "v", "V∥", "V⊥", "Comb", "Del.", "Det."]
ETIQUETAS_SALIDA = ["Giro", "Gas-Freno"]

# Sprite: el auto mide 5.6 m de largo y 2.2 m de ancho (con ruedas).
SPRITE_ANCHO = 140
SPRITE_ALTO = 360
LARGO_AUTO_M = 5.6

# ---------------------------------------------------------------------------
# Libreas por equipo (secciones por auto)
# ---------------------------------------------------------------------------

SECCIONES_LIBREA = ("carroceria", "alerones", "acentos", "numero")

# Librea Reox Lab (la histórica del sprite): respaldo si no existe
# libreas.json junto a este módulo.
LIBREA_REOX = {
    "nombre": "Reox Lab",
    "siglas": "REOX",
    "carroceria": "#80001E",
    "alerones": "#80001E",
    "acentos": "#CCA757",
    "numero": "#CCA757",
}

RUTA_LIBREAS_DEFECTO = Path(__file__).resolve().parent / "libreas.json"


def color_desde_hex(valor):
    """Normaliza un color a tupla RGB (0-255).

    Acepta ``"#RRGGBB"``, ``"RRGGBB"`` o una tupla/lista de 3 enteros.
    Lanza ``ValueError`` si el formato no es válido.
    """
    if isinstance(valor, (tuple, list)):
        if len(valor) != 3:
            raise ValueError(f"Color RGB con {len(valor)} componentes: {valor!r}")
        rgb = tuple(int(c) for c in valor)
        if any(c < 0 or c > 255 for c in rgb):
            raise ValueError(f"Componente RGB fuera de 0-255: {valor!r}")
        return rgb
    if isinstance(valor, str):
        texto = valor.strip().lstrip("#")
        if len(texto) != 6:
            raise ValueError(f"Color hexadecimal no válido: {valor!r} (se espera RRGGBB)")
        try:
            return tuple(int(texto[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            raise ValueError(f"Color hexadecimal no válido: {valor!r}") from None
    raise ValueError(f"Color no válido: {valor!r}")


def normalizar_librea(librea):
    """Valida una librea y devuelve sus 4 secciones como tuplas RGB.

    La librea de entrada es un dict con las secciones ``carroceria``,
    ``alerones``, ``acentos`` y ``numero`` (hex ``"#RRGGBB"`` o RGB).
    Se conservan ``nombre`` y ``siglas`` (cadenas, opcionales) y se
    descartan las demás claves. Lanza ``ValueError`` si falta una
    sección o un color no es válido.
    """
    if not isinstance(librea, dict):
        raise ValueError(f"La librea debe ser un dict, recibido {type(librea).__name__}")
    faltantes = [s for s in SECCIONES_LIBREA if s not in librea]
    if faltantes:
        raise ValueError(
            f"Librea {librea.get('nombre', librea)!r}: faltan las secciones {faltantes}"
        )
    normalizada = {
        "nombre": str(librea.get("nombre", "")),
        "siglas": str(librea.get("siglas", "")),
    }
    for seccion in SECCIONES_LIBREA:
        normalizada[seccion] = color_desde_hex(librea[seccion])
    return normalizada


def cargar_libreas(ruta):
    """Carga libreas desde un JSON: lista de equipos o ``{"equipos": [...]}``.

    Devuelve una lista de libreas normalizadas (ver ``normalizar_librea``).
    Lanza ``ValueError`` si el archivo no trae equipos o alguna librea
    es inválida, y ``FileNotFoundError`` si no existe la ruta.
    """
    ruta = Path(ruta)
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    if isinstance(datos, dict):
        equipos = datos.get("equipos")
        if equipos is None:
            raise ValueError(
                f"{ruta}: el JSON debe ser una lista de equipos o un dict "
                f"con la clave 'equipos'"
            )
    elif isinstance(datos, list):
        equipos = datos
    else:
        raise ValueError(f"{ruta}: se esperaba una lista o un dict con 'equipos'")
    if not equipos:
        raise ValueError(f"{ruta}: no trae ningún equipo")
    return [normalizar_librea(equipo) for equipo in equipos]


def libreas_por_defecto():
    """Libreas del demo: ``demo/libreas.json`` si existe, si no Reox Lab."""
    if RUTA_LIBREAS_DEFECTO.exists():
        return cargar_libreas(RUTA_LIBREAS_DEFECTO)
    return [normalizar_librea(LIBREA_REOX)]


# ---------------------------------------------------------------------------
# Sprite procedural del auto (vista desde arriba, morro hacia arriba, -Y)
# ---------------------------------------------------------------------------


def _arco_puntos(cx, cy, radio, ang_ini_deg, ang_fin_deg, paso_deg=5.0):
    """Puntos de un arco en coords de pantalla (y hacia abajo)."""
    pts = []
    a = ang_ini_deg
    while a <= ang_fin_deg:
        r = math.radians(a)
        pts.append((cx + radio * math.cos(r), cy + radio * math.sin(r)))
        a += paso_deg
    return pts


def crear_sprite_coche(acento=None, numero=1, librea=None):
    """Dibuja el auto F1 (morro arriba) en una Surface de alta resolución.

    Diseño según f1-diseno-auto.webp: alerón delantero con puntas en el
    color de acento, halo en acento, pontones en el color de carrocería
    con franjas de acento, ruedas negras con filo de acento, alerón
    trasero en el color de alerones.

    Args:
        acento: Color RGB del acento distintivo del auto (modo legacy,
            sin librea: va en la franja central del morro y el dorsal).
        numero: Número dorsal del auto (1..N).
        librea: Dict de librea (ver ``normalizar_librea``) con las
            secciones ``carroceria``, ``alerones``, ``acentos`` y
            ``numero``. Si se pasa, manda sobre ``acento``.

    Returns:
        Surface pygame con canal alfa (140x360 px).
    """
    if not pygame.font.get_init():
        pygame.font.init()
    if librea is not None:
        librea = normalizar_librea(librea)
        cuerpo = librea["carroceria"]
        alas = librea["alerones"]
        acento_librea = librea["acentos"]
        color_num = librea["numero"]
        franja = librea["acentos"]
    else:
        cuerpo = VINO
        alas = VINO
        acento_librea = DORADO
        franja = acento if acento is not None else DORADO
        color_num = acento if acento is not None else DORADO

    sup = pygame.Surface((SPRITE_ANCHO, SPRITE_ALTO), pygame.SRCALPHA)
    sup.fill((0, 0, 0, 0))
    cx = SPRITE_ANCHO // 2  # 70

    def rect_redondeado(x, y, w, h, color, radio=8):
        pygame.draw.rect(sup, color, pygame.Rect(x, y, w, h), border_radius=radio)

    # Fondo plano (gris oscuro, asoma a los lados del cuerpo).
    rect_redondeado(44, 20, 52, 330, (38, 38, 42), radio=20)

    # Alerón trasero en color de alerones, con placas y filete de acento.
    rect_redondeado(28, 342, 84, 16, alas, radio=3)
    rect_redondeado(28, 338, 5, 24, acento_librea, radio=2)
    rect_redondeado(107, 338, 5, 24, acento_librea, radio=2)
    pygame.draw.line(sup, acento_librea, (34, 350), (106, 350), 2)

    # Ruedas traseras negras con filo de acento exterior.
    rect_redondeado(10, 286, 30, 52, (10, 10, 12), radio=9)
    rect_redondeado(100, 286, 30, 52, (10, 10, 12), radio=9)
    pygame.draw.line(sup, acento_librea, (12, 292), (12, 332), 3)
    pygame.draw.line(sup, acento_librea, (128, 292), (128, 332), 3)

    # Brazos de suspensión trasera (gris).
    pygame.draw.line(sup, (70, 70, 76), (52, 312), (40, 312), 5)
    pygame.draw.line(sup, (70, 70, 76), (88, 312), (100, 312), 5)

    # Cuerpo / monocasco en color de carrocería (se ensancha hacia atrás).
    pygame.draw.polygon(
        sup, cuerpo,
        [(56, 140), (84, 140), (94, 250), (90, 332), (50, 332), (46, 250)],
    )

    # Franjas de acento longitudinales en los pontones (2 por lado).
    pygame.draw.line(sup, acento_librea, (52, 176), (50, 326), 2)
    pygame.draw.line(sup, acento_librea, (58, 176), (57, 326), 2)
    pygame.draw.line(sup, acento_librea, (88, 176), (90, 326), 2)
    pygame.draw.line(sup, acento_librea, (82, 176), (83, 326), 2)
    # Rejillas de ventilación en los pontones (negro con marco de acento).
    for xx in (50, 78):
        pygame.draw.rect(sup, acento_librea, pygame.Rect(xx, 196, 12, 22), 1)
        for k in range(3):
            pygame.draw.line(sup, (10, 10, 12), (xx + 2, 201 + k * 6), (xx + 10, 201 + k * 6), 2)

    # Espina de acento de la cubierta del motor y rejillas traseras negras.
    pygame.draw.line(sup, acento_librea, (cx, 250), (cx, 330), 2)
    for xx in (58, 78):
        for k in range(4):
            pygame.draw.line(sup, (10, 10, 12), (xx, 286 + k * 7), (xx + 6, 286 + k * 7), 2)

    # Cockpit (negro), halo de ACENTO y toma de aire de acento detrás.
    rect_redondeado(57, 182, 26, 44, (8, 8, 10), radio=10)
    halo = _arco_puntos(cx, 204, 27, 195, 345)
    pygame.draw.lines(sup, acento_librea, False, halo, 7)
    pygame.draw.line(sup, acento_librea, (cx, 177), (cx, 192), 5)
    rect_redondeado(62, 232, 16, 10, acento_librea, radio=2)

    # Morro largo y estrecho (carrocería) con filetes de acento laterales y
    # franja central en el color de acento del auto.
    pygame.draw.polygon(sup, cuerpo, [(66, 8), (74, 8), (84, 150), (56, 150)])
    pygame.draw.line(sup, acento_librea, (64, 12), (58, 146), 2)
    pygame.draw.line(sup, acento_librea, (76, 12), (82, 146), 2)
    pygame.draw.line(sup, franja, (cx, 12), (cx, 146), 2)

    # Brazos de suspensión delantera (gris).
    pygame.draw.line(sup, (70, 70, 76), (58, 102), (40, 102), 5)
    pygame.draw.line(sup, (70, 70, 76), (82, 102), (100, 102), 5)
    pygame.draw.line(sup, (70, 70, 76), (58, 94), (42, 82), 4)
    pygame.draw.line(sup, (70, 70, 76), (82, 94), (98, 82), 4)

    # Ruedas delanteras negras con filo de acento exterior.
    rect_redondeado(12, 76, 28, 48, (10, 10, 12), radio=9)
    rect_redondeado(100, 76, 28, 48, (10, 10, 12), radio=9)
    pygame.draw.line(sup, acento_librea, (14, 82), (14, 118), 3)
    pygame.draw.line(sup, acento_librea, (126, 82), (126, 118), 3)

    # Alerón delantero en color de alerones, con filetes negros y puntas de acento.
    pygame.draw.polygon(sup, alas, [(8, 28), (132, 28), (128, 10), (12, 10)])
    pygame.draw.line(sup, (10, 10, 12), (12, 15), (128, 15), 2)
    pygame.draw.line(sup, (10, 10, 12), (12, 21), (128, 21), 2)
    pygame.draw.line(sup, acento_librea, (22, 12), (22, 26), 2)
    pygame.draw.line(sup, acento_librea, (118, 12), (118, 26), 2)
    rect_redondeado(6, 6, 5, 26, acento_librea, radio=2)
    rect_redondeado(129, 6, 5, 26, acento_librea, radio=2)

    # Número dorsal en la cubierta del motor, en el color de número.
    fuente_num = pygame.font.Font(None, 30)
    texto_num = fuente_num.render(str(numero), True, color_num)
    sup.blit(texto_num, texto_num.get_rect(center=(cx, 300)))

    return sup


def dibujar_escudo(superficie, cx, cy, radio, librea, fuente=None):
    """Dibuja la insignia procedural de un equipo: escudo con sus iniciales.

    Escudo (pentágono con punta abajo) relleno con el color de
    ``carroceria`` de la librea, borde en ``acentos`` y las siglas del
    equipo centradas en el color de ``numero``. Sin imágenes externas
    ni logotipos reales: solo formas y las iniciales del equipo.

    Args:
        superficie: Surface pygame donde dibujar.
        cx, cy: Centro del escudo en píxeles.
        radio: Radio (px) del escudo.
        librea: Librea normalizada (ver ``normalizar_librea``).
        fuente: Fuente pygame opcional; si no se pasa se crea una del
            tamaño adecuado al radio.
    """
    if not pygame.font.get_init():
        pygame.font.init()
    librea = normalizar_librea(librea)
    r = float(radio)
    puntos = [
        (cx - r, cy - 0.7 * r),
        (cx + r, cy - 0.7 * r),
        (cx + r, cy + 0.2 * r),
        (cx, cy + r),
        (cx - r, cy + 0.2 * r),
    ]
    pygame.draw.polygon(superficie, librea["carroceria"], puntos)
    pygame.draw.polygon(
        superficie, librea["acentos"], puntos, max(1, int(round(r * 0.12)))
    )
    siglas = librea["siglas"] or "?"
    if fuente is None:
        fuente = pygame.font.Font(None, max(8, int(round(r * 0.95))))
    texto = fuente.render(siglas, True, librea["numero"])
    superficie.blit(texto, texto.get_rect(center=(int(cx), int(cy - 0.05 * r))))


def angulo_sprite(rumbo):
    """Ángulo (grados) para rotozoom de un sprite con el morro hacia arriba.

    pygame rota en sentido antihorario en pantalla; verificado con un
    sprite de prueba: rotate(90) lleva el morro (arriba) a la izquierda.
    """
    return math.degrees(rumbo) - 90.0


def matrices_pesos(red, genoma):
    """Extrae las matrices de pesos W (n_in x n_out) por capa del genoma.

    Respeta el layout de ``Red``: pesos fila-major (filas = entradas) y
    sesgos a continuación.
    """
    matrices = []
    genoma = np.asarray(genoma, dtype=np.float64)
    for capa in range(len(red.capas) - 1):
        n_in = red.capas[capa]
        n_out = red.capas[capa + 1]
        off = int(red._offsets_arr[capa])
        matrices.append(
            np.array(genoma[off:off + n_in * n_out], dtype=np.float64).reshape(n_in, n_out)
        )
    return matrices


# ---------------------------------------------------------------------------
# Vista de 3 paneles
# ---------------------------------------------------------------------------


class Vista:
    """Renderiza la carrera en una ventana (o superficie offscreen).

    Args:
        pista: Pista a dibujar.
        ancho, alto: Resolución de la ventana (defecto 1600x900; el
            layout escala respecto a esa base). Resoluciones
            recomendadas: 1600x900, 1920x1080, 2560x1440.
        libreas: Libreas por equipo: ``None`` (usa ``libreas.json`` del
            demo si existe, si no la librea Reox Lab), ruta a un JSON,
            o lista de dicts de librea. El auto ``i`` lleva la librea
            ``i % len(libreas)``.
        escala: Zoom en px/m. ``None`` (defecto) = cámara consciente del
            pelotón (ver ``objetivo_camara``): el zoom inicial encuadra el
            bounding box completo de la pista, con ``MARGEN_ENCUADRE_M``
            de margen; en cada frame se acerca hasta ``ESCALA_MAX_PELOTON``
            cuando el pelotón va compacto y se abre hasta ese mínimo
            cuando se dispersa, sin que ningún auto se salga del encuadre.
    """

    def __init__(self, pista: Pista, ancho=ANCHO_BASE, alto=ALTO_BASE,
                 libreas=None, escala=None):
        pygame.init()
        self.pista = pista
        self.ancho = int(ancho)
        self.alto = int(alto)
        if self.ancho <= 0 or self.alto <= 0:
            raise ValueError(f"Resolución no válida: {ancho}x{alto}")
        self.resolucion = (self.ancho, self.alto)
        # Factores de escala del layout respecto a la base 1600x900.
        self.sx = self.ancho / ANCHO_BASE
        self.sy = self.alto / ALTO_BASE
        self.s = min(self.sx, self.sy)
        self.ancho_vista = int(round(ANCHO_VISTA_BASE * self.sx))
        self.ancho_panel = self.ancho - self.ancho_vista

        self.pantalla = pygame.display.set_mode((self.ancho, self.alto))
        pygame.display.set_caption("Neuro-autos — Reox Lab")

        # Fuentes (fuente por defecto de pygame; funciona en headless).
        self.f_titulo = pygame.font.Font(None, max(8, int(round(28 * self.s))))
        self.f_subtitulo = pygame.font.Font(None, max(8, int(round(22 * self.s))))
        self.f_texto = pygame.font.Font(None, max(8, int(round(20 * self.s))))
        self.f_peq = pygame.font.Font(None, max(8, int(round(16 * self.s))))
        self.f_num = pygame.font.Font(None, max(8, int(round(30 * self.s))))
        self._fuentes_escudo: dict = {}

        # Libreas por equipo.
        if libreas is None:
            self.libreas = libreas_por_defecto()
        elif isinstance(libreas, (str, Path)):
            self.libreas = cargar_libreas(libreas)
        else:
            self.libreas = [normalizar_librea(l) for l in libreas]

        # Sprites pre-renderizados por (librea, número).
        self._sprites: dict = {}

        # Polilíneas de los bordes (muros) reconstruidas desde muros():
        # muros() devuelve (2n, 4) = muro izquierdo seguido del derecho.
        n = pista.centro.shape[0]
        muros = pista.muros()
        self.borde_izq = np.vstack((muros[:n, :2], muros[n - 1, 2:4]))
        self.borde_der = np.vstack((muros[n:, :2], muros[-1, 2:4]))
        self._poligono_asfalto = np.vstack(
            (self.borde_izq, self.borde_der[::-1])
        )

        # Bounding box de la pista (muros) y auto-ajuste de escala/cámara.
        todos = np.vstack((self.borde_izq, self.borde_der))
        min_x, min_y = float(todos[:, 0].min()), float(todos[:, 1].min())
        max_x, max_y = float(todos[:, 0].max()), float(todos[:, 1].max())
        self.bbox_m = (min_x, min_y, max_x, max_y)
        self.centro_pista = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
        if escala is None:
            m = MARGEN_ENCUADRE_M
            self.escala = min(
                self.ancho_vista / (max_x - min_x + 2 * m),
                self.alto / (max_y - min_y + 2 * m),
            )
        else:
            self.escala = float(escala)
        # Zoom inicial: encuadre de toda la pista (auto-ajuste). En cada
        # frame la cámara consciente del pelotón acerca el zoom (hasta
        # ESCALA_MAX_PELOTON) cuando el pelotón va compacto y lo abre
        # (sin bajar de este mínimo) cuando se dispersa.
        self.cam = self.centro_pista
        self.escala_min = self.escala
        self.escala_max = ESCALA_MAX_PELOTON * self.s
        self.grupo_trasero: list = []
        self.mostrar_grupo_trasero = False

        # Minimapa: encuadre de toda la pista en su rect escalado.
        self.mm_rect = pygame.Rect(
            int(round(790 * self.sx)), int(round(12 * self.sy)),
            int(round(320 * self.sx)), int(round(208 * self.sy)),
        )
        margen = 6.0
        self.mm_escala = min(
            (self.mm_rect.width - 16) / (max_x - min_x + 2 * margen),
            (self.mm_rect.height - 16) / (max_y - min_y + 2 * margen),
        )
        self.mm_origen = (
            self.mm_rect.centerx - (min_x + max_x) / 2 * self.mm_escala,
            self.mm_rect.centery + (min_y + max_y) / 2 * self.mm_escala,
        )

    # -- transformaciones ---------------------------------------------------

    def mundo_a_pantalla(self, x, y):
        """Coords de mundo (y hacia arriba) -> coords de pantalla (y abajo)."""
        cx, cy = self.ancho_vista / 2.0, self.alto / 2.0
        return (
            cx + (x - self.cam[0]) * self.escala,
            cy - (y - self.cam[1]) * self.escala,
        )

    def mundo_a_minimapa(self, x, y):
        ox, oy = self.mm_origen
        return (ox + x * self.mm_escala, oy - y * self.mm_escala)

    def objetivo_camara(self, coches):
        """(escala, centro) que encuadra al pelotón en el panel de zoom.

        El zoom es el mayor que encuadra el bounding box de todos los
        autos (con ``MARGEN_PELOTON_M`` de margen), acotado entre el
        encuadre de toda la pista (``escala_min``: ningún auto se sale
        del encuadre aunque el pelotón se reparta por todo el circuito)
        y ``escala_max`` (pelotón compacto: autos lo más grandes
        posible). El centro es el centro del bounding box del pelotón,
        sujetado para que la vista no se salga del bounding box de la
        pista (sin mostrar vacío más allá de los muros).
        """
        xs = [c.x for c in coches]
        ys = [c.y for c in coches]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        m = MARGEN_PELOTON_M
        escala = min(
            self.ancho_vista / (max_x - min_x + 2 * m),
            self.alto / (max_y - min_y + 2 * m),
        )
        escala = max(self.escala_min, min(self.escala_max, escala))
        cx = self._centro_sujeto(
            (min_x + max_x) / 2.0, self.ancho_vista / escala,
            self.bbox_m[0], self.bbox_m[2],
        )
        cy = self._centro_sujeto(
            (min_y + max_y) / 2.0, self.alto / escala,
            self.bbox_m[1], self.bbox_m[3],
        )
        return escala, (cx, cy)

    @staticmethod
    def _centro_sujeto(centro, tam_vista, lo, hi):
        """Sujeta ``centro`` para que una vista de tamaño ``tam_vista`` no
        se salga del intervalo [lo, hi] (si la vista es mayor que el
        intervalo, el centro es el centro del intervalo)."""
        if tam_vista >= (hi - lo):
            return (lo + hi) / 2.0
        mitad = tam_vista / 2.0
        return min(max(centro, lo + mitad), hi - mitad)

    def _grupo_trasero(self, coches, lider):
        """Índices de los autos con más de GAP_GRUPO_TRASERO_M de
        retraso en progreso respecto al líder."""
        s_lider = coches[lider].s_total
        return [i for i, c in enumerate(coches)
                if s_lider - c.s_total > GAP_GRUPO_TRASERO_M]

    def librea_de(self, indice):
        """Librea del auto ``indice`` (0-based), o ``None`` si no hay."""
        if not self.libreas:
            return None
        return self.libreas[indice % len(self.libreas)]

    def color_equipo(self, indice):
        """Color representativo del auto ``indice`` (carrocería o acento)."""
        librea = self.librea_de(indice)
        if librea is None:
            return ACENTOS[indice % len(ACENTOS)]
        return librea["carroceria"]

    def _fuente_escudo(self, radio):
        tam = max(8, int(round(radio * 0.95)))
        if tam not in self._fuentes_escudo:
            self._fuentes_escudo[tam] = pygame.font.Font(None, tam)
        return self._fuentes_escudo[tam]

    def sprite(self, indice):
        """Sprite pre-renderizado del auto ``indice`` (0-based)."""
        librea = self.librea_de(indice)
        if librea is None:
            clave = ("acento", ACENTOS[indice % len(ACENTOS)], indice + 1)
            if clave not in self._sprites:
                base = crear_sprite_coche(ACENTOS[indice % len(ACENTOS)], indice + 1)
                self._sprites[clave] = self._escalar_sprite(base)
            return self._sprites[clave]
        clave = ("librea", indice % len(self.libreas), indice + 1)
        if clave not in self._sprites:
            base = crear_sprite_coche(numero=indice + 1, librea=librea)
            self._sprites[clave] = self._escalar_sprite(base)
        return self._sprites[clave]

    def _escalar_sprite(self, base):
        """Escala el sprite base (140x360) al factor de resolución."""
        if self.s == 1.0:
            return base
        return pygame.transform.smoothscale(
            base,
            (int(round(SPRITE_ANCHO * self.s)), int(round(SPRITE_ALTO * self.s))),
        )

    # -- render principal ---------------------------------------------------

    def render(self, estado):
        """Dibuja un frame completo. ``estado`` es un dict (ver demo)."""
        coches = estado["coches"]
        genomas = estado["genomas"]
        observaciones = estado["observaciones"]
        salidas = estado["salidas"]
        paso = estado["paso"]

        orden = sorted(range(len(coches)), key=lambda i: coches[i].s_total)
        lider = orden[-1]
        top = orden[::-1]  # de mayor a menor progreso
        # Cámara consciente del pelotón: acerca el zoom si va compacto,
        # lo abre si se dispersa (sin bajar del encuadre de toda la pista).
        self.escala, self.cam = self.objetivo_camara(coches)
        self.grupo_trasero = self._grupo_trasero(coches, lider)
        self.mostrar_grupo_trasero = bool(self.grupo_trasero) and (
            self.escala < UMBRAL_ZOOM_GRUPO * self.escala_max
        )

        self.pantalla.fill(FONDO)
        self._dibujar_pista()
        self._dibujar_rayos(coches, top[:3])
        self._viento_lider_ms = 0.0
        self._viento_semilla = None
        if estado.get("viento") is not None:
            self._dibujar_viento(estado["viento"], paso, coches[lider])
        self._dibujar_coches(coches, orden, lider)
        self._dibujar_minimapa(coches, top, lider)
        if self.mostrar_grupo_trasero:
            self._dibujar_grupo_trasero(coches, lider)
        self._dibujar_panel(coches, genomas, observaciones, salidas, top, lider, paso)
        return self.pantalla

    def _dibujar_pista(self):
        # Asfalto: polígono borde izquierdo + borde derecho invertido.
        pts = [self.mundo_a_pantalla(x, y) for x, y in self._poligono_asfalto]
        pygame.draw.polygon(self.pantalla, ASFALTO, pts)
        # Muros claros a ambos lados.
        for borde in (self.borde_izq, self.borde_der):
            pts = [self.mundo_a_pantalla(x, y) for x, y in borde]
            pygame.draw.lines(self.pantalla, MURO, True, pts, max(1, int(round(3 * self.s))))
        # Línea central discontinua (trazos de 3 m cada 6 m).
        total = self.pista.longitud_total
        s = 0.0
        while s < total:
            x0, y0, _ = self.pista.punto_en(s)
            x1, y1, _ = self.pista.punto_en(s + 3.0)
            pygame.draw.line(
                self.pantalla, LINEA_CENTRAL,
                self.mundo_a_pantalla(x0, y0), self.mundo_a_pantalla(x1, y1),
                max(1, int(round(2 * self.s))),
            )
            s += 6.0
        # Línea de salida (s = 0): trazo blanco perpendicular a la pista.
        x0, y0, tang = self.pista.punto_en(0.0)
        nx, ny = -math.sin(tang), math.cos(tang)
        a = self.pista.semiancho
        pygame.draw.line(
            self.pantalla, (245, 245, 240),
            self.mundo_a_pantalla(x0 - nx * a, y0 - ny * a),
            self.mundo_a_pantalla(x0 + nx * a, y0 + ny * a),
            max(1, int(round(4 * self.s))),
        )

    def _dibujar_rayos(self, coches, indices_top3):
        """Rayos sensores dorados del top 3 hasta el punto de impacto.

        Por sphere tracing, como en ``Coches.observacion``: lo que se
        dibuja es lo que el auto «ve» (la diferencia frente a la
        intersección directa es <= 1e-9 m, invisible a 1440p).
        """
        for k, i in enumerate(indices_top3):
            coche = coches[i]
            if coche.terminado():
                continue
            angulos = coche.rumbo + coche.angulos_rayos_rad
            # Alcance efectivo con nieve (como en Coches.observacion):
            # en seco es exactamente r_max.
            r_ef = r_max_efectivo(
                coche.r_max, coche.pista.semiancho, coche.nieve_mm_h
            )
            dists = rayos_sphere_tracing(
                coche.x, coche.y, angulos,
                coche.pista.centro, coche.pista.sdf_margen,
                coche.segmentos_muro, r_ef,
            )
            ox, oy = self.mundo_a_pantalla(coche.x, coche.y)
            grosor = max(1, int(round((2 if k == 0 else 1) * self.s)))
            for ang, d in zip(angulos, dists):
                ex = coche.x + float(d) * math.cos(float(ang))
                ey = coche.y + float(d) * math.sin(float(ang))
                px, py = self.mundo_a_pantalla(ex, ey)
                pygame.draw.line(self.pantalla, DORADO, (ox, oy), (px, py), grosor)
                pygame.draw.circle(self.pantalla, DORADO, (int(px), int(py)), max(1, int(round(3 * self.s))))

    def _dibujar_viento(self, viento, paso, lider):
        """Flechas del campo de viento sobre el zoom (rejilla cada 14 m).

        Cada flecha nace en un punto de la rejilla visible y apunta en la
        dirección del viento ahí, con longitud 2 m por cada m/s (|W| = 4 m/s
        -> flecha de 8 m). La magnitud del viento en el líder queda en
        ``self._viento_lider_ms`` para el HUD del panel derecho. En el
        túnel de Mónaco el campo se atenúa (factor_tunel) como en la
        física: la ``s`` de cada punto se lee por proyección.
        """
        import math as _math

        t = paso * lider.DT
        escala_flecha = 2.0  # metros de flecha por (m/s) de viento
        paso_rejilla = 14.0
        cx, cy = self.cam
        x0, x1 = cx - self.ancho_vista / 2 / self.escala, cx + self.ancho_vista / 2 / self.escala
        y0, y1 = cy - self.alto / 2 / self.escala, cy + self.alto / 2 / self.escala
        gx = x0 - (x0 % paso_rejilla)
        while gx <= x1:
            gy = y0 - (y0 % paso_rejilla)
            while gy <= y1:
                # Sin túnel el viento no depende de s: se evita
                # proyectar cada punto de la rejilla en cada frame.
                if getattr(viento, "tunel_s", None) is None:
                    s_proy = 0.0
                else:
                    s_proy, _, _ = self.pista.proyectar(gx, gy)
                w = viento.viento_en_con_s(gx, gy, t, s_proy)
                mag = float((w[0] ** 2 + w[1] ** 2) ** 0.5)
                if mag >= 0.3:
                    px0, py0 = self.mundo_a_pantalla(gx, gy)
                    px1, py1 = self.mundo_a_pantalla(
                        gx + float(w[0]) * escala_flecha,
                        gy + float(w[1]) * escala_flecha,
                    )
                    pygame.draw.line(
                        self.pantalla, VIENTO_CIAN, (px0, py0), (px1, py1),
                        max(1, int(round(3 * self.s))),
                    )
                    ang = _math.atan2(-(py1 - py0), px1 - px0)
                    for da in (2.6, -2.6):
                        ex = px1 + 10 * self.s * _math.cos(ang + da)
                        ey = py1 - 10 * self.s * _math.sin(ang + da)
                        pygame.draw.line(
                            self.pantalla, VIENTO_CIAN, (px1, py1), (ex, ey),
                            max(1, int(round(3 * self.s))),
                        )
                gy += paso_rejilla
            gx += paso_rejilla
        w_lider = lider.viento_actual()
        self._viento_lider_ms = float((w_lider[0] ** 2 + w_lider[1] ** 2) ** 0.5)
        self._viento_semilla = getattr(viento, "semilla", None)

    def _dibujar_coches(self, coches, orden, lider):
        """Autos ordenados por progreso (el líder se dibuja el último)."""
        for i in orden:
            coche = coches[i]
            spr = self.sprite(i)
            factor = (LARGO_AUTO_M * self.escala) / spr.get_height()
            rot = pygame.transform.rotozoom(
                spr, angulo_sprite(coche.rumbo), factor
            )
            if coche.terminado():
                rot.set_alpha(110)  # chocado/estancado: atenuado en su sitio
            px, py = self.mundo_a_pantalla(coche.x, coche.y)
            rect = rot.get_rect(center=(int(px), int(py)))
            self.pantalla.blit(rot, rect)
            if i == lider:
                radio = max(rect.width, rect.height) / 2 + 5 * self.s
                pygame.draw.circle(
                    self.pantalla, DORADO, (int(px), int(py)), int(radio),
                    max(1, int(round(3 * self.s))),
                )

    def _dibujar_minimapa(self, coches, top, lider):
        overlay = pygame.Surface(
            (self.mm_rect.width, self.mm_rect.height), pygame.SRCALPHA
        )
        overlay.fill((10, 12, 16, 190))
        pygame.draw.rect(overlay, (90, 92, 100), overlay.get_rect(), 1)

        def mm(x, y):
            ox, oy = self.mm_origen
            return (
                ox + x * self.mm_escala - self.mm_rect.x,
                oy - y * self.mm_escala - self.mm_rect.y,
            )

        # Pista completa (asfalto claro sobre fondo oscuro).
        pts = [mm(x, y) for x, y in self._poligono_asfalto]
        pygame.draw.polygon(overlay, (90, 94, 102), pts)
        # Autos como puntos con el color de su librea; líder dorado con anillo.
        for i, coche in enumerate(coches):
            px, py = mm(coche.x, coche.y)
            if i == lider:
                pygame.draw.circle(overlay, DORADO, (int(px), int(py)), max(1, int(round(6 * self.s))))
                pygame.draw.circle(overlay, DORADO, (int(px), int(py)), max(1, int(round(9 * self.s))), max(1, int(round(2 * self.s))))
            else:
                pygame.draw.circle(
                    overlay, self.color_equipo(i), (int(px), int(py)),
                    max(1, int(round(3 * self.s))),
                )
        # Rectángulo dorado = área que muestra la cámara principal.
        x0, y0 = self.cam[0] - self.ancho_vista / 2 / self.escala, self.cam[1] + self.alto / 2 / self.escala
        x1, y1 = self.cam[0] + self.ancho_vista / 2 / self.escala, self.cam[1] - self.alto / 2 / self.escala
        p0 = mm(x0, y0)
        p1 = mm(x1, y1)
        pygame.draw.rect(
            overlay, DORADO,
            pygame.Rect(
                min(p0[0], p1[0]), min(p0[1], p1[1]),
                abs(p1[0] - p0[0]), abs(p1[1] - p0[1]),
            ), max(1, int(round(2 * self.s))),
        )
        self.pantalla.blit(overlay, self.mm_rect.topleft)
        etiqueta = self.f_peq.render("MINIMAPA", True, TEXTO_TENUE)
        self.pantalla.blit(
            etiqueta,
            (self.mm_rect.x + int(round(6 * self.sx)), self.mm_rect.y + int(round(4 * self.sy))),
        )

    def _dibujar_grupo_trasero(self, coches, lider):
        """Recuadro con los autos de atrás ampliados (respaldo del zoom).

        Solo se muestra cuando el pelotón está disperso (el zoom tuvo que
        abrirse): un segundo encuadre, abajo a la izquierda de la vista
        principal, centrado en el bounding box del grupo trasero con su
        propio zoom (acotado por arriba por ``escala_max``), con la pista
        y cada auto trasero como punto con el color de su librea.
        """
        sx, sy, s = self.sx, self.sy, self.s
        rect = pygame.Rect(
            int(round(12 * sx)), self.alto - int(round(12 * sy)) - int(round(208 * sy)),
            int(round(320 * sx)), int(round(208 * sy)),
        )
        self.rect_grupo_trasero = rect
        overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        overlay.fill((10, 12, 16, 190))
        pygame.draw.rect(overlay, (90, 92, 100), overlay.get_rect(), 1)

        xs = [coches[i].x for i in self.grupo_trasero]
        ys = [coches[i].y for i in self.grupo_trasero]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        m = 8.0
        escala = min(
            (rect.width - 16) / (max_x - min_x + 2 * m),
            (rect.height - 16) / (max_y - min_y + 2 * m),
        )
        escala = min(escala, self.escala_max)
        ox = rect.centerx - (min_x + max_x) / 2 * escala
        oy = rect.centery + (min_y + max_y) / 2 * escala

        def gt(x, y):
            return (
                ox + x * escala - rect.x,
                oy - y * escala - rect.y,
            )

        pts = [gt(x, y) for x, y in self._poligono_asfalto]
        pygame.draw.polygon(overlay, (90, 94, 102), pts)
        # El primero del grupo trasero (más cerca del líder) con anillo.
        primero = max(self.grupo_trasero, key=lambda i: coches[i].s_total)
        for i in self.grupo_trasero:
            px, py = gt(coches[i].x, coches[i].y)
            pygame.draw.circle(
                overlay, self.color_equipo(i), (int(px), int(py)),
                max(1, int(round(4 * s))),
            )
            if i == primero:
                pygame.draw.circle(
                    overlay, DORADO, (int(px), int(py)),
                    max(1, int(round(7 * s))), max(1, int(round(2 * s))),
                )
        self.pantalla.blit(overlay, rect.topleft)
        etiqueta = self.f_peq.render("GRUPO TRASERO", True, TEXTO_TENUE)
        self.pantalla.blit(
            etiqueta,
            (rect.x + int(round(6 * sx)), rect.y + int(round(4 * sy))),
        )

    # -- panel derecho ------------------------------------------------------

    def _dibujar_panel(self, coches, genomas, observaciones, salidas, top, lider, paso):
        x0 = self.ancho_vista
        sx, sy, s = self.sx, self.sy, self.s
        pygame.draw.rect(
            self.pantalla, PANEL_FONDO, pygame.Rect(x0, 0, self.ancho_panel, self.alto)
        )
        pygame.draw.line(self.pantalla, DORADO, (x0, 0), (x0, self.alto), max(1, int(round(2 * s))))

        coche_lider = coches[lider]
        titulo = self.f_titulo.render(
            f"RED NEURONAL · LÍDER #{lider + 1}", True, DORADO
        )
        self.pantalla.blit(titulo, (x0 + int(round(20 * sx)), int(round(14 * sy))))
        pygame.draw.line(
            self.pantalla, (70, 70, 78),
            (x0 + int(round(20 * sx)), int(round(48 * sy))),
            (self.ancho - int(round(20 * sx)), int(round(48 * sy))), 1,
        )

        self._dibujar_red(coche_lider, genomas[lider], observaciones[lider], salidas[lider])

        # Clasificación top 5, con el escudo procedural de cada equipo.
        y = int(round(478 * sy))
        self.pantalla.blit(
            self.f_subtitulo.render("CLASIFICACIÓN", True, DORADO),
            (x0 + int(round(20 * sx)), y),
        )
        pygame.draw.line(
            self.pantalla, (70, 70, 78),
            (x0 + int(round(20 * sx)), y + int(round(26 * sy))),
            (self.ancho - int(round(20 * sx)), y + int(round(26 * sy))), 1,
        )
        total = self.pista.longitud_total
        radio_escudo = int(round(13 * s))
        for pos, i in enumerate(top[:5]):
            c = coches[i]
            yy = y + int(round(36 * sy)) + pos * int(round(44 * sy))
            progreso = max(0.0, min(1.0, c.s_total / total))
            color = DORADO if pos == 0 else TEXTO
            if pos == 0:
                pygame.draw.rect(
                    self.pantalla, (52, 43, 22),
                    pygame.Rect(x0 + int(round(8 * sx)), yy - int(round(4 * sy)),
                                self.ancho_panel - int(round(16 * sx)), int(round(38 * sy))),
                )
            # Escudo del equipo (insignia procedural con sus iniciales).
            librea = self.librea_de(i)
            if librea is not None:
                dibujar_escudo(
                    self.pantalla,
                    x0 + int(round(10 * sx)) + radio_escudo,
                    yy + int(round(9 * sy)),
                    radio_escudo, librea,
                    fuente=self._fuente_escudo(radio_escudo),
                )
            self.pantalla.blit(
                self.f_texto.render(f"#{pos + 1}", True, color),
                (x0 + int(round(42 * sx)), yy),
            )
            self.pantalla.blit(
                self.f_texto.render(f"Auto {i + 1:02d}", True, color),
                (x0 + int(round(84 * sx)), yy),
            )
            bx, bw = x0 + int(round(168 * sx)), int(round(170 * sx))
            pygame.draw.rect(
                self.pantalla, (50, 52, 58),
                pygame.Rect(bx, yy + int(round(5 * sy)), bw, int(round(12 * sy))),
            )
            color_barra = librea["acentos"] if librea is not None else ACENTOS[i % len(ACENTOS)]
            pygame.draw.rect(
                self.pantalla, color_barra,
                pygame.Rect(bx, yy + int(round(5 * sy)),
                            max(2, int(bw * progreso)), int(round(12 * sy))),
            )
            self.pantalla.blit(
                self.f_texto.render(f"{progreso * 100:4.0f}% · {c.v:4.1f} m/s", True, TEXTO),
                (x0 + int(round(348 * sx)), yy),
            )

        # HUD.
        y = int(round(716 * sy))
        pygame.draw.line(
            self.pantalla, (70, 70, 78),
            (x0 + int(round(20 * sx)), y), (self.ancho - int(round(20 * sx)), y), 1,
        )
        tiempo = paso * coches[0].DT
        f_max = getattr(coche_lider, "F_max", 0.0)
        pct_comb = (
            100.0 * coche_lider.combustible / f_max
            if f_max > 0.0 and hasattr(coche_lider, "combustible")
            else 100.0
        )
        pct_desg = 100.0 * getattr(coche_lider, "desgaste", 1.0)
        total_vueltas = int(getattr(self.pista, "vueltas_carrera", 1) or 1)
        hud = [
            f"VUELTA  {coche_lider.vueltas} / {total_vueltas}",
            f"TIEMPO  {tiempo:6.2f} s",
            f"APTITUD LÍDER  {coche_lider.aptitud():7.1f}",
            f"PASO  {paso} / {coches[0].max_pasos}",
            f"COMBUSTIBLE  {pct_comb:3.0f}%",
            f"DESGASTE  {pct_desg:3.0f}%",
        ]
        if getattr(self, "_viento_semilla", None) is not None:
            hud.append(
                f"VIENTO  {self._viento_lider_ms:4.1f} m/s (semilla {self._viento_semilla})"
            )
        for k, linea in enumerate(hud):
            self.pantalla.blit(
                self.f_texto.render(linea, True, TEXTO),
                (x0 + int(round(20 * sx)), y + int(round(12 * sy)) + k * int(round(20 * sy))),
            )
        self.pantalla.blit(
            self.f_peq.render("Reox Lab · neuro-autos", True, TEXTO_TENUE),
            (x0 + int(round(20 * sx)), self.alto - int(round(24 * sy))),
        )

    def _dibujar_red(self, coche, genoma, obs, salida):
        """Diagrama de la red neuronal: nodos con brillo según activación, aristas según peso×activación."""
        x0 = self.ancho_vista
        sx, sy, s = self.sx, self.sy, self.s
        acts = coche.red.activaciones(genoma, obs)
        pesos = matrices_pesos(coche.red, genoma)

        col_x = [x0 + int(round(75 * sx)), x0 + int(round(245 * sx)), x0 + int(round(380 * sx))]
        n_ent = len(acts[0])
        paso_y_ent = min(42, 340 / max(1, n_ent - 1)) * sy
        ys_entrada = [int(round(86 * sy)) + i * int(round(paso_y_ent)) for i in range(n_ent)]
        ys_oculta = [int(round(107 * sy)) + i * int(round(52 * sy)) for i in range(6)]
        ys_salida = [int(round(190 * sy)), int(round(300 * sy))]
        columnas_y = [ys_entrada, ys_oculta, ys_salida]
        radios = [max(2, int(round(r * s))) for r in (13, 15, 17)]

        def color_nodo(v, es_tanh=True):
            """Brillo según |v|; dorado si v>=0, azul si v<0."""
            mag = abs(v) if es_tanh else min(1.0, max(0.0, v))
            base = (30, 30, 36)
            objetivo = DORADO if v >= 0 else AZUL_NEG
            return tuple(
                int(base[k] + (objetivo[k] - base[k]) * mag) for k in range(3)
            )

        # Aristas (debajo de los nodos): color por signo de peso×activación.
        for capa in range(2):
            for i, a_in in enumerate(acts[capa]):
                for j in range(len(acts[capa + 1])):
                    contrib = float(pesos[capa][i, j]) * float(a_in)
                    mag = min(1.0, abs(contrib))
                    if mag < 0.08:
                        continue
                    color = tuple(
                        int(40 + (c - 40) * mag)
                        for c in (DORADO if contrib >= 0 else AZUL_NEG)
                    )
                    grosor = max(1, int(round((1 if mag < 0.5 else (2 if mag < 1.0 else 3)) * s)))
                    pygame.draw.line(
                        self.pantalla, color,
                        (col_x[capa], columnas_y[capa][i]),
                        (col_x[capa + 1], columnas_y[capa + 1][j]),
                        grosor,
                    )

        # Nodos.
        for capa, ys in enumerate(columnas_y):
            es_tanh = capa in (0, 1)  # entrada 0..1 y oculta tanh: brillo por valor
            for i, y in enumerate(ys):
                v = float(acts[capa][i])
                if capa == 2:
                    v_disp = math.tanh(v / 2.0)  # salida lineal -> brillo acotado
                    color = color_nodo(v_disp)
                elif capa == 0:
                    color = color_nodo(v, es_tanh=False)
                else:
                    color = color_nodo(v)
                pygame.draw.circle(
                    self.pantalla, color, (col_x[capa], y), radios[capa]
                )
                pygame.draw.circle(
                    self.pantalla, (90, 92, 100), (col_x[capa], y), radios[capa], 1
                )

        # Etiquetas de entrada (a la izquierda) y de salida (a la derecha).
        for i, etiqueta in enumerate(ETIQUETAS_ENTRADA[:len(ys_entrada)]):
            surf = self.f_peq.render(etiqueta, True, TEXTO_TENUE)
            self.pantalla.blit(
                surf, surf.get_rect(right=col_x[0] - int(round(18 * sx)), centery=ys_entrada[i])
            )
        for i, etiqueta in enumerate(ETIQUETAS_SALIDA):
            surf = self.f_peq.render(etiqueta, True, TEXTO_TENUE)
            self.pantalla.blit(
                surf, (col_x[2] + int(round(24 * sx)), ys_salida[i] - int(round(8 * sy)))
            )

        # Valores de salida del líder.
        steer, v_obj = coche.accion_desde_salida(salida)
        info = self.f_texto.render(
            f"Giro {steer:+.2f}  ·  v objetivo {v_obj:4.1f} m/s  ·  v {coche.v:4.1f} m/s",
            True, TEXTO,
        )
        self.pantalla.blit(info, (x0 + int(round(20 * sx)), int(round(440 * sy))))
