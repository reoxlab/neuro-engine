"""Pruebas de la vista (resoluciones, libreas, auto-ajuste, escudos).

Se renderiza offscreen (SDL_VIDEODRIVER=dummy): no hace falta pantalla.
Carreras reales pero cortas: los genomas se toman del checkpoint
``runs/coches-200-g27-s42/checkpoint-gen-027`` sin evaluar (los élites
van primero), 4 autos, como hace el demo con ``--sin-evaluar``.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # env sin pytest (intel-python): la suite unittest
    import unittest  # no ejecuta estas funciones (estilo pytest); el
    # módulo solo debe importar sin error, así que se salta entero.

    raise unittest.SkipTest("test_vista requiere pytest (no instalado)")

from neuro_engine.carrera import Carrera
from neuro_engine.evolucion import cargar_checkpoint
from neuro_engine.pista import pista_monaco, pista_por_defecto
from vista import (
    MARGEN_ENCUADRE_M,
    RESOLUCIONES_SOPORTADAS,
    Vista,
    cargar_libreas,
    crear_sprite_coche,
    dibujar_escudo,
    normalizar_librea,
)

REPO = Path(__file__).resolve().parent.parent
DEMO = REPO / "demo"
CHECKPOINT = REPO / "runs" / "coches-200-g27-s42" / "checkpoint-gen-027"

RESOLUCIONES = RESOLUCIONES_SOPORTADAS


def _genomas(n=4):
    poblacion, _, _, _ = cargar_checkpoint(str(CHECKPOINT))
    return poblacion[:n].copy()


def _carrera(pista, n=4, max_pasos=1500):
    return Carrera(pista=pista, genomas=_genomas(n), max_pasos=max_pasos, semilla=42)


def _estado(carrera):
    return {
        "coches": carrera.coches,
        "genomas": carrera.genomas,
        "observaciones": carrera.observaciones,
        "salidas": carrera.salidas,
        "paso": carrera.paso_num,
        "pista": "test",
        "viento": None,
    }


def _render(vista_obj, carrera):
    return vista_obj.render(_estado(carrera))


# ---------------------------------------------------------------------------
# Libreas
# ---------------------------------------------------------------------------


def test_libreas_json_once_equipos_con_cuatro_secciones():
    libreas = cargar_libreas(DEMO / "libreas.json")
    assert len(libreas) == 11
    siglas = set()
    for librea in libreas:
        for seccion in ("carroceria", "alerones", "acentos", "numero"):
            rgb = librea[seccion]
            assert len(rgb) == 3
            assert all(isinstance(c, int) and 0 <= c <= 255 for c in rgb)
        assert librea["nombre"]
        assert librea["siglas"] and len(librea["siglas"]) <= 3
        siglas.add(librea["siglas"])
    assert len(siglas) == 11  # siglas únicas


def test_normalizar_librea_rechaza_seccion_faltante_y_hex_malo():
    incompleta = {"nombre": "X", "carroceria": "#FF0000", "alerones": "#000000",
                  "acentos": "#FFFFFF"}  # falta "numero"
    with pytest.raises(ValueError, match="numero"):
        normalizar_librea(incompleta)
    with pytest.raises(ValueError):
        normalizar_librea({"carroceria": "#ZZZZZZ", "alerones": "#000000",
                           "acentos": "#FFFFFF", "numero": "#FFFFFF"})


def test_sprite_usa_las_secciones_de_la_librea():
    libreas = cargar_libreas(DEMO / "libreas.json")
    mclaren = libreas[0]
    assert mclaren["siglas"] == "MCL"
    sup = crear_sprite_coche(numero=1, librea=mclaren)
    assert sup.get_size() == (140, 360)
    pixeles = np.array([[sup.get_at((x, y))[:3] for x in range(140)]
                        for y in range(360)])
    n_carroceria = int((pixeles == mclaren["carroceria"]).all(axis=2).sum())
    n_numero = int((pixeles == mclaren["numero"]).all(axis=2).sum())
    assert n_carroceria > 500  # monocasco + morro en papaya
    assert n_numero > 0  # dorsal en el color de número
    # Dos libreas distintas dan sprites distintos.
    ferrari = crear_sprite_coche(numero=1, librea=libreas[1])
    assert not np.array_equal(
        np.array([[sup.get_at((x, y))[:3] for x in range(140)] for y in range(360)]),
        np.array([[ferrari.get_at((x, y))[:3] for x in range(140)] for y in range(360)]),
    )


def test_escudo_dibuja_colores_y_siglas_de_cada_equipo():
    import pygame

    libreas = cargar_libreas(DEMO / "libreas.json")
    for librea in libreas:
        sup = pygame.Surface((80, 80), pygame.SRCALPHA)
        sup.fill((0, 0, 0, 0))
        dibujar_escudo(sup, 40, 40, 20, librea)
        pixeles = np.array([[sup.get_at((x, y))[:3] for x in range(80)]
                            for y in range(80)])
        assert int((pixeles == librea["carroceria"]).all(axis=2).sum()) > 100
        assert int((pixeles == librea["acentos"]).all(axis=2).sum()) > 10


# ---------------------------------------------------------------------------
# Resoluciones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resolucion", RESOLUCIONES)
def test_render_offscreen_en_tres_resoluciones(resolucion):
    ancho, alto = resolucion
    vista_obj = Vista(pista_por_defecto(), ancho=ancho, alto=alto)
    carrera = _carrera(pista_por_defecto())
    for _ in range(5):
        carrera.paso()
    pantalla = _render(vista_obj, carrera)
    assert pantalla.get_size() == (ancho, alto)
    # El frame no es un fondo uniforme: hay pista, autos y panel.
    pixeles = np.array([[pantalla.get_at((x, y))[:3]
                         for x in range(0, ancho, 7)]
                        for y in range(0, alto, 7)])
    colores_unicos = len(np.unique(pixeles.reshape(-1, 3), axis=0))
    assert colores_unicos > 50


def test_render_monaco_a_2560x1440():
    vista_obj = Vista(pista_monaco(), ancho=2560, alto=1440)
    carrera = _carrera(pista_monaco())
    for _ in range(5):
        carrera.paso()
    pantalla = _render(vista_obj, carrera)
    assert pantalla.get_size() == (2560, 1440)


# ---------------------------------------------------------------------------
# Auto-ajuste de escala
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nombre_pista", ["defecto", "monaco"])
@pytest.mark.parametrize("resolucion", [(1600, 900), (2560, 1440)])
def test_autoajuste_encuadra_la_pista_completa(nombre_pista, resolucion):
    ancho, alto = resolucion
    pista = pista_por_defecto() if nombre_pista == "defecto" else pista_monaco()
    vista_obj = Vista(pista, ancho=ancho, alto=alto)
    min_x, min_y, max_x, max_y = vista_obj.bbox_m
    m = MARGEN_ENCUADRE_M
    escala_esperada = min(
        vista_obj.ancho_vista / (max_x - min_x + 2 * m),
        vista_obj.alto / (max_y - min_y + 2 * m),
    )
    assert vista_obj.escala == pytest.approx(escala_esperada)
    assert vista_obj.cam == pytest.approx(vista_obj.centro_pista)
    # Las 4 esquinas del bounding box caen dentro del panel de zoom.
    for x, y in ((min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)):
        px, py = vista_obj.mundo_a_pantalla(x, y)
        assert -1 <= px <= vista_obj.ancho_vista + 1
        assert -1 <= py <= vista_obj.alto + 1


@pytest.mark.parametrize("nombre_pista", ["defecto", "monaco"])
def test_autos_no_salen_del_encuadre_al_recorrer_la_pista(nombre_pista):
    pista = pista_por_defecto() if nombre_pista == "defecto" else pista_monaco()
    vista_obj = Vista(pista, ancho=1600, alto=900)
    carrera = _carrera(pista)
    # Semidiagonal del auto (2,8 m de medio largo, 1,1 m de medio ancho).
    mitad_diag = float(np.hypot(2.8, 1.1)) * vista_obj.escala
    for _ in range(600):
        carrera.paso()
        if carrera.paso_num % 50 == 0:
            _render(vista_obj, carrera)
            for coche in carrera.coches:
                px, py = vista_obj.mundo_a_pantalla(coche.x, coche.y)
                assert mitad_diag <= px <= vista_obj.ancho_vista - mitad_diag
                assert mitad_diag <= py <= vista_obj.alto - mitad_diag
        if all(c.terminado() for c in carrera.coches):
            break


# ---------------------------------------------------------------------------
# CLI de resolución (demo_monaco)
# ---------------------------------------------------------------------------


def test_parse_resolucion():
    from demo_monaco import parse_resolucion

    assert parse_resolucion("1600x900") == (1600, 900)
    assert parse_resolucion("1920x1080") == (1920, 1080)
    assert parse_resolucion("2560x1440") == (2560, 1440)
    import argparse

    for mala in ("2560", "2560x", "x1440", "0x900", "2560x0", "-1x900", "2560X1440x2", "ancho"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_resolucion(mala)


# ---------------------------------------------------------------------------
# Cámara consciente del pelotón
# ---------------------------------------------------------------------------


def _colocar_en_s(carrera, posiciones_s):
    """Coloca cada auto en la pista en el progreso ``s`` dado (metros).

    Posiciones deterministas para el escenario de pelotón disperso:
    no se avanza la física, solo se sitúan los autos sobre la pista.
    """
    for coche, s in zip(carrera.coches, posiciones_s):
        x, y, tang = _pista_de(carrera).punto_en(float(s))
        coche.x, coche.y, coche.rumbo = float(x), float(y), float(tang)
        coche.s_total = float(s)


def _pista_de(carrera):
    # La pista se recupera del primer coche (Coches guarda pista en .pista).
    return carrera.coches[0].pista


def test_camara_peloton_compacto_acerca_zoom_al_maximo():
    pista = pista_por_defecto()
    vista_obj = Vista(pista, ancho=1600, alto=900)
    carrera = _carrera(pista)
    _colocar_en_s(carrera, [10, 12, 14, 16])
    _render(vista_obj, carrera)
    assert vista_obj.escala == pytest.approx(vista_obj.escala_max)
    assert vista_obj.mostrar_grupo_trasero is False
    # La cámara sigue al pelotón, no al centro de la pista.
    assert vista_obj.cam != pytest.approx(vista_obj.centro_pista)


def test_camara_peloton_disperso_abre_zoom_y_muestra_grupo_trasero():
    pista = pista_por_defecto()
    vista_obj = Vista(pista, ancho=1600, alto=900)
    carrera = _carrera(pista)
    # Pelotón repartido por toda la pista (411 m): líder en 390, resto atrás.
    _colocar_en_s(carrera, [390, 260, 130, 0])
    _render(vista_obj, carrera)
    assert vista_obj.escala_min <= vista_obj.escala < vista_obj.escala_max
    assert vista_obj.grupo_trasero == [1, 2, 3]
    assert vista_obj.mostrar_grupo_trasero is True
    # El recuadro se dibuja abajo a la izquierda y contiene puntos del grupo.
    rect = vista_obj.rect_grupo_trasero
    assert rect.x == 12 and rect.bottom == 900 - 12
    pixeles = np.array([[vista_obj.pantalla.get_at((x, y))[:3]
                         for x in range(rect.x, rect.right)]
                        for y in range(rect.y, rect.bottom)])
    for i in vista_obj.grupo_trasero:
        color = vista_obj.color_equipo(i)
        assert int((pixeles == color).all(axis=2).sum()) > 0


def test_camara_peloton_disperso_ningun_auto_fuera_de_encuadre():
    for pista, posiciones in (
        (pista_por_defecto(), [390, 260, 130, 0]),
        (pista_monaco(), [580, 400, 200, 20]),
    ):
        vista_obj = Vista(pista, ancho=1600, alto=900)
        carrera = _carrera(pista)
        _colocar_en_s(carrera, posiciones)
        _render(vista_obj, carrera)
        # El zoom no baja del encuadre de toda la pista.
        assert vista_obj.escala >= vista_obj.escala_min
        mitad_diag = float(np.hypot(2.8, 1.1)) * vista_obj.escala
        for coche in carrera.coches:
            px, py = vista_obj.mundo_a_pantalla(coche.x, coche.y)
            assert mitad_diag <= px <= vista_obj.ancho_vista - mitad_diag
            assert mitad_diag <= py <= vista_obj.alto - mitad_diag


def test_objetivo_camara_sujeta_la_vista_dentro_de_la_pista():
    pista = pista_por_defecto()
    vista_obj = Vista(pista, ancho=1600, alto=900)
    carrera = _carrera(pista)
    # Pelotón compacto pegado a un extremo de la pista.
    _colocar_en_s(carrera, [0, 2, 4, 6])
    escala, (cx, cy) = vista_obj.objetivo_camara(carrera.coches)
    assert escala == pytest.approx(vista_obj.escala_max)
    min_x, min_y, max_x, max_y = vista_obj.bbox_m
    assert min_x + vista_obj.ancho_vista / 2 / escala <= cx <= max_x - vista_obj.ancho_vista / 2 / escala
    assert min_y + vista_obj.alto / 2 / escala <= cy <= max_y - vista_obj.alto / 2 / escala
