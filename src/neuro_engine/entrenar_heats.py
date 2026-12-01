"""CLI para entrenar o reanudar una fase del currículo de heats."""

import argparse
from pathlib import Path

import numpy as np

from .entrenamiento_heats import (
    GENERACIONES_POR_FASE,
    MAX_PASOS_HEAT,
    SEMILLAS_REOXLAB,
    entrenar_heats,
    sembrar_poblacion,
)
from .evolucion import ConfigEvolucion, cargar_checkpoint


def main(argv: list[str] | None = None) -> int:
    """Lee los argumentos argv, ejecuta la fase solicitada y devuelve cero al completarla."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--semillas", type=Path, default=SEMILLAS_REOXLAB)
    parser.add_argument("--semilla", type=int)
    parser.add_argument("--generaciones", type=int, help="Duración total de la fase.")
    parser.add_argument("--max-pasos", type=int)
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--n-salidas", type=int, choices=(2, 3), default=None,
                        help="Salidas de la red en los heats (2 por defecto; 3 usa pedales).")
    parser.add_argument("--resume", type=Path, help="Base del checkpoint, sin extensión.")
    args = parser.parse_args(argv)
    cfg = ConfigEvolucion()
    generacion = inicio_fase = 0
    generaciones = args.generaciones
    max_pasos = args.max_pasos
    semilla = args.semilla
    n_salidas = 2 if args.n_salidas is None else args.n_salidas
    if args.resume is None:
        if args.fase == 2:
            parser.error("La fase 2 requiere un checkpoint final de fase 1 o uno de fase 2.")
        semilla = 42 if semilla is None else semilla
        if semilla < 0:
            parser.error("La semilla debe ser no negativa.")
        rng = np.random.default_rng(semilla)
        poblacion = sembrar_poblacion(args.semillas, rng, n_salidas=n_salidas)
    else:
        poblacion, generacion, rng, meta = cargar_checkpoint(args.resume)
        fase_anterior = meta.get("fase")
        if fase_anterior == args.fase:
            inicio_fase = meta["inicio_fase"]
            planeadas = meta["total_generaciones"] - inicio_fase
            if generaciones is not None and generaciones != planeadas:
                parser.error("Al reanudar una fase se conserva su duración planeada.")
            generaciones = planeadas
        elif (fase_anterior == 1 and args.fase == 2
              and generacion == meta["total_generaciones"]):
            inicio_fase = generacion
        else:
            parser.error("El checkpoint no permite iniciar o reanudar la fase solicitada.")
        if semilla is not None and semilla != meta["semilla"]:
            parser.error("Al reanudar se conserva la semilla del checkpoint.")
        if max_pasos is not None and max_pasos != meta["max_pasos"]:
            parser.error("Al reanudar se conserva el límite de pasos del checkpoint.")
        semilla = meta["semilla"]
        max_pasos = meta["max_pasos"]
        cfg = ConfigEvolucion(**meta["config_evolucion"])
        n_salidas = meta.get("n_salidas", 2)
        if args.n_salidas is not None and args.n_salidas != n_salidas:
            parser.error("Al reanudar se conserva el número de salidas del checkpoint.")
    if generaciones is None:
        generaciones = GENERACIONES_POR_FASE[args.fase]
    if max_pasos is None:
        max_pasos = MAX_PASOS_HEAT
    if max_pasos < 1 or generacion >= inicio_fase + generaciones:
        parser.error("Se requiere un límite de pasos positivo y una fase con generaciones pendientes.")
    entrenar_heats(
        poblacion, cfg, rng, fase=args.fase, semilla=semilla,
        inicio_fase=inicio_fase, generacion_inicial=generacion,
        generaciones=generaciones, dir_salida=args.salida, max_pasos=max_pasos,
        verbose=True, n_salidas=n_salidas,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
