"""Entrenamiento corto de verificación de cohetes por nivel.

Usa el motor compartido (``neuro_engine.entrenar.entrenar``) con el ambiente
``Cohetes`` en el nivel pedido y evalúa después el mejor genoma en 20 semillas
fijas para contar aterrizajes. No toca ``entrenar.py``: es solo un cliente de
su función ``entrenar``.

Ejemplo:
    python scripts/entrenar_cohetes.py --nivel torre --poblacion 200 \\
        --generaciones 5 --semilla 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuro_engine.ambientes.cohetes import NIVELES_VALIDOS, VIENTO_NIVEL, Cohetes
from neuro_engine.entrenar import entrenar
from neuro_engine.evolucion import ConfigEvolucion


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Lee los argumentos de línea de comandos del entrenamiento de cohetes.

    Args:
        argv: Argumentos a parsear (``None`` usa ``sys.argv``).

    Returns:
        Espacio de nombres con ``nivel``, ``viento``, ``poblacion``,
        ``generaciones``, ``semilla`` y ``salida``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nivel",
        choices=list(NIVELES_VALIDOS),
        default="base",
        help="Nivel del entorno (base, torre, invertido o viento).",
    )
    parser.add_argument(
        "--viento",
        type=float,
        default=None,
        help="Aceleración lateral en m/s^2 (por defecto VIENTO_NIVEL si el "
        "nivel es viento, 0.0 en el resto).",
    )
    parser.add_argument("--poblacion", type=int, default=200)
    parser.add_argument("--generaciones", type=int, default=5)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="Ruta del JSON con el resumen (por defecto runs/cohetes-...).",
    )
    return parser.parse_args(argv)


def _evaluar_mejor(
    ambiente: Cohetes, genoma: np.ndarray, n_semillas: int = 20, semilla_base: int = 9000
) -> dict[str, float | int]:
    """Evalúa un genoma en semillas fijas y cuenta aterrizajes.

    Args:
        ambiente: Ambiente ya configurado en el nivel a evaluar.
        genoma: Genoma (82 parámetros) a evaluar.
        n_semillas: Cantidad de semillas consecutivas desde ``semilla_base``.
        semilla_base: Primera semilla de la evaluación.

    Returns:
        Diccionario con ``aterrizajes``, ``n`` y ``aptitud_media``.
    """
    aterrizajes = 0
    aptitudes: list[float] = []
    for i in range(n_semillas):
        resultado = ambiente.ejecutar_episodio(genoma, seed=semilla_base + i)
        aptitudes.append(float(resultado["aptitud"]))
        if bool(resultado["telemetria"]["aterrizado"]):
            aterrizajes += 1
    return {
        "aterrizajes": aterrizajes,
        "n": n_semillas,
        "aptitud_media": float(np.mean(aptitudes)),
    }


def main(argv: list[str] | None = None) -> int:
    """Ejecuta el entrenamiento corto y escribe el resumen en JSON.

    Args:
        argv: Argumentos de línea de comandos (``None`` usa ``sys.argv``).

    Returns:
        Código de salida (0 si todo fue bien).
    """
    args = _parse_args(argv)
    viento = args.viento
    if viento is None:
        viento = VIENTO_NIVEL if args.nivel == "viento" else 0.0
    ambiente = Cohetes(nivel=args.nivel, viento=viento)
    cfg = ConfigEvolucion(tam_poblacion=args.poblacion)
    resultado = entrenar(
        ambiente,
        cfg,
        generaciones=args.generaciones,
        semilla=args.semilla,
        verbose=True,
    )
    evaluacion = _evaluar_mejor(ambiente, resultado["mejor_genoma"])
    resumen = {
        "nivel": args.nivel,
        "viento": viento,
        "poblacion": args.poblacion,
        "generaciones": args.generaciones,
        "semilla": args.semilla,
        "mejor_aptitud": float(resultado["mejor_aptitud"]),
        "historial": [
            {
                "generacion": h["generacion"],
                "max": h["max"],
                "media": h["media"],
                "mediana": h["mediana"],
                "min": h["min"],
            }
            for h in resultado["historial"]
        ],
        "evaluacion_mejor_20_semillas": evaluacion,
    }
    ruta = args.salida
    if ruta is None:
        ruta = (
            Path(__file__).resolve().parents[1]
            / "runs"
            / f"cohetes-{args.nivel}-g{args.generaciones}-s{args.semilla}.json"
        )
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mejor aptitud: {resumen['mejor_aptitud']:.2f}")
    print(
        "Mejor genoma en 20 semillas: "
        f"{evaluacion['aterrizajes']}/{evaluacion['n']} aterrizajes, "
        f"aptitud media {evaluacion['aptitud_media']:.2f}"
    )
    print(f"Resumen en {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
