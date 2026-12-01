"""Configuración común de las pruebas: render offscreen y rutas del repo."""

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

REPO = Path(__file__).resolve().parent.parent
for _ruta in (REPO / "src", REPO / "demo"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))
