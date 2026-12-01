"""Entrena, reanuda o exporta el currículo escalonado de Mónaco."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .entrenamiento_curriculo import ETAPAS, entrenar_curriculo, exportar_escuderia, indices_finalistas
from .entrenamiento_heats import GENERACIONES_POR_FASE, SEMILLAS_REOXLAB, sembrar_poblacion
from .evolucion import ConfigEvolucion, cargar_checkpoint


def main(argv: list[str] | None = None) -> int:
    """Procesa argv y devuelve cero al completar la etapa o la exportación.

    Sin checkpoint se siembra A desde ReoxLab. Al reanudar, se restaura el
    generador evolutivo y se conserva la semilla y el plan de la etapa activa.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--etapa", choices=tuple(ETAPAS))
    modo.add_argument("--exportar", action="store_true", help="Exporta la escudería desde C.")
    parser.add_argument("--sonda", choices=("v5", "v6"), default=None,
                        help="Sonda de selección para la exportación (v5: un heat corto; v6: 3 heats largos). "
                             "Solo tiene efecto con --exportar; con --etapa se rechaza.")
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--resume", type=Path, help="Base del checkpoint, sin extensión.")
    parser.add_argument("--semilla", type=int)
    parser.add_argument("--generaciones", type=int, help="Duración total de la etapa, para pruebas.")
    args = parser.parse_args(argv)
    if args.exportar:
        if args.resume is None or args.semilla is not None or args.generaciones is not None:
            parser.error("La exportación requiere --resume y --salida.")
        try:
            exportar_escuderia(args.resume, args.salida, metodo=args.sonda or "v5")
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return 0

    if args.sonda is not None:
        parser.error("--sonda solo tiene efecto con --exportar; con --etapa no se usa ninguna sonda.")
    etapa = ETAPAS[args.etapa]
    generaciones = args.generaciones
    if generaciones is not None and not 1 <= generaciones <= etapa.generaciones:
        parser.error("La duración debe estar entre 1 y 6 generaciones.")
    semilla = args.semilla
    if semilla is not None and semilla < 0:
        parser.error("La semilla debe ser no negativa.")
    cfg = ConfigEvolucion()
    inicio = generacion = 0
    mejor_previa = -np.inf
    if args.resume is None:
        if args.etapa != "A":
            parser.error("Las etapas B y C requieren un checkpoint.")
        semilla = 42 if semilla is None else semilla
        rng = np.random.default_rng(semilla)
        poblacion = sembrar_poblacion(SEMILLAS_REOXLAB, rng)
    else:
        poblacion, guardada, rng, meta = cargar_checkpoint(args.resume)
        if semilla is not None and semilla != meta["semilla"]:
            parser.error("Al reanudar se conserva la semilla del checkpoint.")
        semilla = meta["semilla"]
        cfg = ConfigEvolucion(**meta["config_evolucion"])
        fase = meta.get("fase")
        anterior = meta.get("etapa")
        if fase == 3 and anterior == args.etapa:
            inicio = meta["inicio_etapa"]
            generacion = guardada
            planeadas = meta["fin_etapa"] - inicio
            if generaciones is not None and generaciones != planeadas:
                parser.error("Al reanudar se conserva la duración planeada.")
            generaciones = planeadas
            etapa = replace(
                etapa, max_pasos=meta["max_pasos"], tam_heat=meta["tam_heat"],
                n_evaluaciones=meta["n_evaluaciones"],
            )
            mejor_previa = meta["mejor_etapa"]
        elif (fase == 3 and (anterior, args.etapa) in {("A", "B"), ("B", "C")}
              and guardada == meta["fin_etapa"]):
            inicio = generacion = guardada
        elif not (fase == 2 and args.etapa == "A"
                  and guardada == meta["total_generaciones"] == sum(GENERACIONES_POR_FASE.values())):
            parser.error("El checkpoint no permite iniciar o reanudar la etapa solicitada.")

    if generaciones is not None:
        etapa = replace(etapa, generaciones=generaciones)
    if generacion >= inicio + etapa.generaciones:
        parser.error("La etapa ya está completa.")
    finalistas = indices_finalistas(poblacion, SEMILLAS_REOXLAB) if generacion == 0 else None
    entrenar_curriculo(
        poblacion, cfg, rng, nombre=args.etapa, etapa=etapa, semilla=semilla,
        inicio=inicio, generacion=generacion, salida=args.salida,
        finalistas=finalistas, mejor_previa=mejor_previa,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
