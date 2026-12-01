"""Mide los muros v1 y v3 con el autopiloto escalar de las pruebas."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_muro_v3 import correr_heat, tabla_heat


def main() -> None:
    """Imprime la comparación de cuatro autos por muro en Mónaco.

    correr_heat usa cuatro neuronas ocultas para v3 y el ancho por
    defecto para v1. Devuelve None.
    """
    resultados = {muro: correr_heat(muro) for muro in ("v1", "v3")}
    print(tabla_heat(resultados))


if __name__ == "__main__":
    main()
