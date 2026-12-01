"""Motor compartido de neuroevolución para la serie de Reox Lab.

Núcleo genérico (red neuronal de genoma plano, rayos 2D con Numba,
algoritmo genético asexual) + ambientes: coches, cohetes, voladores,
serpientes y naves.
"""

from .red import Red, contar_parametros
from .rayos import rayos_distancia, rayo_segmento, rayos_sphere_tracing
from .evolucion import ConfigEvolucion, siguiente_generacion
from .ambiente import Ambiente
from .precalentar import precalentar

__all__ = [
    "Red",
    "contar_parametros",
    "rayos_distancia",
    "rayos_sphere_tracing",
    "rayo_segmento",
    "ConfigEvolucion",
    "siguiente_generacion",
    "Ambiente",
    "precalentar",
]

__version__ = "0.1.0"
