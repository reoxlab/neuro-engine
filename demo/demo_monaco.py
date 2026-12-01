"""Carrera de neuro-autos: los N mejores genomas de un checkpoint en pista.

Uso interactivo (sesión gráfica):
    python demo/demo_monaco.py [--checkpoint RUTA] [--coches N] [--pista monaco|spa|suzuka|...|defecto]
        [--resolucion 2560x1440] [--librea libreas.json] [--clave-clima monaco]
        [--evaluacion-lote | --sin-evaluacion-lote]

Resoluciones: 1600x900 (defecto), 1920x1080 y 2560x1440 (óptimo para
grabar con OBS a 1440p60). El layout, el sprite, las fuentes y el HUD
escalan con la resolución; el zoom se auto-ajusta al bounding box de
la pista. --librea carga libreas por equipo (ver demo/libreas.json).

Uso headless (sin pantalla; guarda PNGs):
    SDL_VIDEODRIVER=dummy python demo/demo_monaco.py --headless --frames 600 \\
        --out frames --checkpoint runs/coches-200-g27-s42/checkpoint-gen-027

La carrera avanza todos los autos a DT=1/60 y termina cuando el líder
completa 1 vuelta, todos los autos terminan (choque/estancamiento/límite
de pasos) o se agotan los pasos/frames pedidos.

Los N mejores genomas se obtienen evaluando TODA la población del
checkpoint (un episodio por genoma, ~10 s para 200) y quedándose con los
de mayor aptitud; con --sin-evaluar se toman los N primeros del
checkpoint tal cual (el entrenamiento guarda los élites primero, así que
también son los mejores conocidos, sin el coste de evaluar).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

CHECKPOINT_DEFECTO = REPO / "runs" / "coches-200-g27-s42" / "checkpoint-gen-027"

try:
    from neuro_engine.registro_pistas import ORDEN_CALENDARIO as _PISTAS_F1

    _PISTAS_CHOICES = ["defecto", *_PISTAS_F1]
except ImportError:
    _PISTAS_CHOICES = ["defecto", "monaco"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=str, default=str(CHECKPOINT_DEFECTO),
        help="Ruta base del checkpoint (.json + .npz, sin extensión o con ella).",
    )
    parser.add_argument(
        "--coches", type=int, default=12,
        help="Número de autos en carrera (por defecto 12).",
    )
    parser.add_argument(
        "--pista", choices=_PISTAS_CHOICES, default="defecto",
        help="Pista: 'defecto' o una de las 24 de F1 por clave "
             "('monaco', 'spa', 'suzuka'...).",
    )
    parser.add_argument(
        "--resolucion", type=parse_resolucion, default=(1600, 900),
        help="Resolución ANCHOxALTO de la ventana (1600x900 por defecto; "
             "1920x1080 y 2560x1440 también; 2560x1440 es el máximo óptimo "
             "para grabar con OBS a 1440p60).",
    )
    parser.add_argument(
        "--librea", type=str, default=None,
        help="JSON de libreas por equipo (secciones carroceria, alerones, "
             "acentos y numero por equipo; ver demo/libreas.json). Por "
             "defecto usa demo/libreas.json si existe.",
    )
    parser.add_argument(
        "--max-pasos", type=int, default=1500,
        help="Límite de pasos por episodio (por defecto 1500).",
    )
    parser.add_argument(
        "--semilla", type=int, default=42,
        help="Semilla de los episodios de evaluación y de la salida.",
    )
    parser.add_argument(
        "--sin-evaluar", action="store_true",
        help="No evaluar la población: tomar los N primeros genomas del "
             "checkpoint (los élites van primero).",
    )
    parser.add_argument(
        "--viento-semilla", type=int, default=None,
        help="Semilla del campo de viento (misma semilla, mismo viento).",
    )
    parser.add_argument(
        "--legacy", action="store_true",
        help="Modo legacy: observación v1 (8 entradas, 68 parámetros).",
    )
    parser.add_argument(
        "--clave-clima", type=str, default=None,
        help="Clave de pista F1 para muestrear el clima del día "
             "(lluvia, nieve y viento base de la sede).",
    )
    parser.add_argument(
        "--semilla-clima", type=int, default=None,
        help="Semilla del muestreo del clima (con --clave-clima; "
             "por defecto 42). Sin --clave-clima no tiene efecto.",
    )
    parser.add_argument(
        "--evaluacion-lote", action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluar la población por lotes con flota (activado por "
             "defecto; --sin-evaluacion-lote usa el camino escalar).",
    )
    parser.add_argument(
        "--sin-precalentar", action="store_true",
        help="No precalentar los núcleos Numba al arranque.",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Sin ventana: usa el driver dummy de SDL y guarda PNGs.",
    )
    parser.add_argument(
        "--frames", type=int, default=600,
        help="Frames a simular en modo headless (por defecto 600).",
    )
    parser.add_argument(
        "--out", type=str, default=str(REPO / "demo-frames"),
        help="Directorio donde guardar los PNGs en modo headless.",
    )
    return parser.parse_args(argv)


def parse_resolucion(texto):
    """Valida ``ANCHOxALTO`` y devuelve ``(ancho, alto)`` en píxeles.

    Acepta 1600x900 (defecto), 1920x1080 y 2560x1440 (máximo óptimo para
    OBS a 1440p60), y en general cualquier resolución positiva; si supera
    2560x1440 avisa de que 2560x1440 es el máximo recomendado.
    """
    partes = texto.split("x")
    if len(partes) != 2:
        raise argparse.ArgumentTypeError(
            f"Resolución no válida: {texto!r} (se espera ANCHOxALTO, p. ej. 2560x1440)"
        )
    try:
        ancho, alto = int(partes[0]), int(partes[1])
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Resolución no válida: {texto!r} (se espera ANCHOxALTO, p. ej. 2560x1440)"
        ) from None
    if ancho <= 0 or alto <= 0:
        raise argparse.ArgumentTypeError(
            f"Resolución no válida: {texto!r} (ancho y alto deben ser positivos)"
        )
    if ancho > 2560 or alto > 1440:
        print(f"AVISO: {ancho}x{alto} supera el máximo óptimo 2560x1440.")
    return (ancho, alto)


def ruta_checkpoint(ruta):
    """Quita la extensión .json/.npz si la trae (cargar_checkpoint no la quiere)."""
    p = Path(ruta)
    if p.suffix in (".json", ".npz"):
        return str(p.with_suffix(""))
    return str(p)


def cargar_pista(nombre):
    """Pista pedida por clave F1 (registro_pistas) o la de defecto."""
    from neuro_engine.pista import pista_por_defecto

    if nombre == "defecto":
        return pista_por_defecto(), "defecto"
    try:
        from neuro_engine.registro_pistas import pista_por_nombre

        pista = pista_por_nombre(nombre)
        return pista, pista.clave_pista
    except (ImportError, AttributeError, ValueError):
        print(f"AVISO: pista {nombre!r} no disponible; se sigue con la de defecto.")
        return pista_por_defecto(), "defecto"


def mejores_genomas(poblacion, n, max_pasos, semilla, evaluar=True,
                    viento=None, legacy=False, pista=None, clima=None,
                    usar_lote=True):
    """Devuelve (genomas, aptitudes) de los n mejores de la población.

    La evaluación se hace sobre ``pista`` (no sobre la pista por
    defecto) y, por defecto, por lotes con ``evaluar_poblacion_lote``
    (mismo resultado que el camino escalar, mucho más rápido).
    """
    from neuro_engine.ambientes.coches import Coches

    n = min(n, poblacion.shape[0])
    if not evaluar:
        print(f"Sin evaluar: se toman los {n} primeros genomas del checkpoint.")
        return poblacion[:n].copy(), None

    print(f"Evaluando {poblacion.shape[0]} genomas del checkpoint (un episodio c/u)...")
    t0 = time.time()
    # Los genomas legacy (68) se adaptan solos a v2 (80) en ejecutar_episodio.
    amb = Coches(
        pista=pista, max_pasos=max_pasos, viento=viento, legacy=legacy,
        clima=clima,
    )
    semillas = [semilla + i for i in range(poblacion.shape[0])]
    if usar_lote:
        from neuro_engine.flota import evaluar_poblacion_lote

        aptitudes, _ = evaluar_poblacion_lote(
            amb, poblacion, semillas, max_pasos=max_pasos
        )
        aptitudes = np.asarray(aptitudes, dtype=np.float64)
    else:
        aptitudes = np.empty(poblacion.shape[0], dtype=np.float64)
        for i, genoma in enumerate(poblacion):
            resultado = amb.ejecutar_episodio(genoma, max_pasos=max_pasos, seed=semilla + i)
            aptitudes[i] = float(resultado["aptitud"])
    orden = np.argsort(-aptitudes, kind="stable")
    print(f"Evaluación en {time.time() - t0:.1f} s; mejor aptitud: {aptitudes[orden[0]]:.2f}")
    return poblacion[orden[:n]].copy(), aptitudes[orden[:n]]


def main(argv=None):
    args = parse_args(argv)

    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    import pygame

    from neuro_engine.ambientes.coches import Coches
    from neuro_engine.carrera import Carrera
    from neuro_engine.evolucion import cargar_checkpoint
    from neuro_engine.pista import pista_por_defecto  # noqa: F401  (por si hace falta)
    from neuro_engine.precalentar import precalentar
    from neuro_engine.viento import CampoViento
    from vista import Vista

    if not args.sin_precalentar:
        _t0_precalentar = time.perf_counter()
        _tiempos_precalentar = precalentar()
        print(
            "Precalentamiento Numba: "
            f"{len(_tiempos_precalentar)} núcleos en "
            f"{time.perf_counter() - _t0_precalentar:.2f} s"
        )

    pista, nombre_pista = cargar_pista(args.pista)
    print(f"Pista: {nombre_pista} (longitud {pista.longitud_total:.1f} m)")

    viento = CampoViento(args.viento_semilla) if args.viento_semilla is not None else None
    if viento is not None:
        print(f"Viento: semilla {viento.semilla}, base {viento.base}, "
              f"amplitudes {viento.amplitudes}")

    clima = None
    if args.clave_clima is not None:
        from neuro_engine.clima_pistas import muestra_clima

        semilla_clima = args.semilla_clima if args.semilla_clima is not None else 42
        clima = muestra_clima(args.clave_clima, semilla_clima)
        print(f"Clima {args.clave_clima} (semilla {semilla_clima}): {clima}")
    elif args.semilla_clima is not None:
        print("AVISO: --semilla-clima sin --clave-clima no tiene efecto.")

    poblacion, generacion, _rng, meta = cargar_checkpoint(ruta_checkpoint(args.checkpoint))
    print(f"Checkpoint gen-{generacion}: población {poblacion.shape}, meta={meta}")
    genomas, aptitudes = mejores_genomas(
        poblacion, args.coches, args.max_pasos, args.semilla,
        evaluar=not args.sin_evaluar, viento=viento, legacy=args.legacy,
        pista=pista, clima=clima, usar_lote=args.evaluacion_lote,
    )
    if aptitudes is not None:
        print("Aptitudes elegidas:", ", ".join(f"{a:.1f}" for a in aptitudes))

    # La carrera coloca los autos en parrilla (2 columnas, filas cada 8 m)
    # y resuelve las colisiones entre autos (OBB vs OBB) en cada paso.
    carrera = Carrera(
        pista=pista, genomas=genomas,
        max_pasos=args.max_pasos, semilla=args.semilla,
        viento=viento, legacy=args.legacy,
        clima=clima,
        semilla_clima=args.semilla_clima,
    )
    # Carrera adapta los genomas legacy (68) a v2 (80); la vista y el
    # resto del demo deben usar los adaptados, no los originales.
    genomas = carrera.genomas
    coches = carrera.coches

    ancho, alto = args.resolucion
    if args.librea is not None:
        from vista import cargar_libreas
        libreas = cargar_libreas(args.librea)
        print(f"Libreas: {len(libreas)} equipos de {args.librea}")
    else:
        libreas = None  # Vista usa demo/libreas.json si existe
    print(f"Resolución: {ancho}x{alto}")
    vista = Vista(pista, ancho=ancho, alto=alto, libreas=libreas)
    reloj = pygame.time.Clock()
    limite_pasos = args.frames if args.headless else args.max_pasos

    out_dir = Path(args.out) if args.headless else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    # Frames en los que se guarda un PNG (3 momentos distintos).
    frames_png = sorted({max(1, args.frames // 4), max(1, args.frames // 2),
                         max(1, (3 * args.frames) // 4)})
    pngs_guardados = []

    observaciones = carrera.observaciones
    salidas = carrera.salidas

    paso = 0
    corriendo = True
    while corriendo and paso < limite_pasos:
        if not args.headless:
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    corriendo = False
                elif evento.type == pygame.KEYDOWN and evento.key in (pygame.K_ESCAPE, pygame.K_q):
                    corriendo = False

        # Un paso de carrera: avanza todos los autos y resuelve choques OBB.
        carrera.paso()
        observaciones = carrera.observaciones
        salidas = carrera.salidas
        paso += 1

        # El viento de la vista es el del primer coche: Coches clona
        # el campo al fijar el túnel de Mónaco, así que el objeto
        # original ya no lleva la atenuación y las flechas mentirían
        # en el túnel.
        viento_vista = (
            coches[0].viento
            if coches and getattr(coches[0], "viento", None) is not None
            else viento
        )
        estado = {
            "coches": coches,
            "genomas": genomas,
            "observaciones": observaciones,
            "salidas": salidas,
            "paso": paso,
            "pista": nombre_pista,
            "viento": viento_vista,
        }
        vista.render(estado)

        if args.headless:
            if paso in frames_png:
                ruta_png = out_dir / f"frame-{paso:04d}.png"
                pygame.image.save(vista.pantalla, str(ruta_png))
                pngs_guardados.append(str(ruta_png))
                print(f"PNG guardado: {ruta_png}")
        else:
            pygame.display.flip()
            reloj.tick(60)

        lider = max(coches, key=lambda c: c.s_total)
        if lider.vueltas >= 1:
            print(f"El líder completó 1 vuelta en el paso {paso}.")
            break
        if all(c.terminado() for c in coches):
            print(f"Todos los autos terminaron en el paso {paso}.")
            break

    # Si la carrera terminó antes del último PNG programado, guarda el final.
    if args.headless and len(pngs_guardados) < 3:
        ruta_png = out_dir / f"frame-{paso:04d}-final.png"
        pygame.image.save(vista.pantalla, str(ruta_png))
        pngs_guardados.append(str(ruta_png))
        print(f"PNG guardado: {ruta_png}")

    ranking = sorted(range(len(coches)), key=lambda i: coches[i].s_total, reverse=True)
    print(f"\nCarrera terminada en {paso} pasos ({paso * Coches.DT:.2f} s). Top 5:")
    for pos, i in enumerate(ranking[:5]):
        c = coches[i]
        print(
            f"  #{pos + 1} Auto {i + 1:02d}: s_total={c.s_total:7.1f} m "
            f"({100 * c.s_total / pista.longitud_total:5.1f}%) "
            f"v={c.v:4.1f} m/s aptitud={c.aptitud():7.1f} "
            f"vueltas={c.vueltas} choques={c.n_choques} "
            f"chocado={c.chocado} estancado={c.estancado}"
        )
    if pngs_guardados:
        print("PNGs:", ", ".join(pngs_guardados))

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
