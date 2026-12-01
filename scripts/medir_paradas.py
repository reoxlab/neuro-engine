"""Compara el servicio de pits con el heat oficial corto de ReoxLab v5.

Se ejecuta con PYTHONPATH=src desde el motor y el juego en ../autodromo.
"""

from functools import partial
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from neuro_engine import carrera as modulo_carrera
from neuro_engine.ambientes.coches import Coches

JUEGO = Path(__file__).resolve().parents[2] / "autodromo"


class CocheSecuencial(Coches):
    """Reproduce el servicio de d30b449 con sus transiciones por fase."""

    def tiempo_parada_estimado(self, F_objetivo: float | None = None) -> float:
        """Devuelve los segundos de servicio para F_objetivo en kg.

        Si se omite el objetivo se usa la estrategia y no se extrae combustible.
        """
        objetivo = float(self.F_max * self.gas_objetivo_frac if F_objetivo is None else F_objetivo)
        objetivo = min(max(objetivo, self.combustible), self.F_max)
        return (
            (self.k_rep * self.dano if self.reparar_en_parada else 0.0)
            + max(0.0, objetivo - self.combustible) / self.pit_caudal
            + (self.pit_tiempo_llantas if self.cambio_ruedas else 0.0)
        )

    def iniciar_parada(self, F_objetivo: float | None = None) -> float:
        """Inicia el servicio y devuelve su duración estimada en segundos.

        F_objetivo permite indicar un objetivo en kg. Se omiten las fases
        deshabilitadas y se conserva el combustible que excede el objetivo.
        """
        objetivo = float(self.F_max * self.gas_objetivo_frac if F_objetivo is None else F_objetivo)
        objetivo = min(max(objetivo, self.combustible), self.F_max)
        self._parada_F_objetivo = objetivo
        self.en_parada = True
        self.v = 0.0
        self._parada_t_reparacion = self.k_rep * self.dano if self.reparar_en_parada else 0.0
        self._parada_t_llantas = self.pit_tiempo_llantas if self.cambio_ruedas else 0.0
        if self._parada_t_reparacion > 0.0:
            self._parada_fase = "reparacion"
        else:
            self._continuar_parada()
        return self.tiempo_parada_estimado(objetivo)

    def _continuar_parada(self) -> None:
        """Selecciona la fase posterior a la reparación o recarga. Devuelve None."""
        if self.combustible < self._parada_F_objetivo - 1e-9:
            self._parada_fase = "repostaje"
        elif self.cambio_ruedas:
            self._parada_fase = "llantas"
        else:
            self._terminar_parada()

    def _paso_parada(self) -> None:
        """Avanza un paso DT de parada en el box (sin moverse ni gastar).

        Fase 1 reparación: ``k_rep * D`` segundos y al final D = 0.
        Fase 2 repostaje: F sube a ``pit_caudal`` hasta el objetivo.
        Fase 3 llantas: ``pit_tiempo_llantas`` segundos y al final W = 1.0.
        """
        self.pasos += 1
        self.tiempo_paradas += self.DT
        self.v = 0.0
        self._pasos_sin_avance = 0
        if self._parada_fase == "reparacion":
            self._parada_t_reparacion -= self.DT
            if self._parada_t_reparacion <= 0.0:
                self.dano = 0.0
                self._continuar_parada()
        elif self._parada_fase == "repostaje":
            self.combustible = min(
                self._parada_F_objetivo,
                self.combustible + self.pit_caudal * self.DT,
            )
            if self.combustible >= self._parada_F_objetivo - 1e-9:
                self._continuar_parada()
        elif self._parada_fase == "llantas":
            self._parada_t_llantas -= self.DT
            if self._parada_t_llantas <= 0.0:
                self.desgaste = 1.0
                self._terminar_parada()


class RegistroParadas:
    """Registra cada servicio en pasos y conserva su estimación al entrar."""

    def iniciar_parada(self, F_objetivo=None):
        """Registra el inicio y el daño, y devuelve el estimado para F_objetivo en kg."""
        self._inicio_servicio = self.pasos
        self._con_reparacion = self.reparar_en_parada and self.dano > 0.0
        self._estimado_servicio = self.tiempo_parada_estimado(F_objetivo)
        return super().iniciar_parada(F_objetivo)

    def _terminar_parada(self):
        """Registra los pasos de servicio al terminar la parada. Devuelve None."""
        super()._terminar_parada()
        duracion = (self.pasos - self._inicio_servicio) * self.DT
        self.servicios.append((duracion, self._con_reparacion, self._estimado_servicio))


class CocheMedido(RegistroParadas, Coches):
    """Servicio en paralelo con registro de paradas."""


class CocheSecuencialMedido(RegistroParadas, CocheSecuencial):
    """Servicio de referencia con registro de paradas."""


def crear_coche(tipo, **kwargs):
    """Construye el tipo de auto con kwargs y devuelve el auto con su registro vacío."""
    coche = tipo(**kwargs)
    coche.servicios = []
    return coche


def medir_heat(correr_heat, parrilla, cfg, secuencial=False):
    """Ejecuta el corto con la parrilla y cfg oficiales y devuelve sus mediciones.

    Secuencial activa los temporizadores y valores anteriores. El total en boxes
    suma pasos de todos los autos desde la entrada hasta el paso de salida
    inclusive. Las estadísticas de servicio usan las paradas completadas.
    """
    tipo = CocheSecuencialMedido if secuencial else CocheMedido
    ajustes = dict(pit_caudal=12.0, pit_tiempo_llantas=2.5, k_rep=10.0) if secuencial else {}
    anterior = {}
    pasos_boxes = [0] * len(parrilla)

    def contar_boxes(carrera):
        """Acumula los pasos avanzados en el carril por auto de carrera. Devuelve None."""
        for i, coche in enumerate(carrera.coches):
            pasos_previos, estaba_en_pits = anterior.get(i, (0, False))
            if coche.en_pits or estaba_en_pits:
                pasos_boxes[i] += coche.pasos - pasos_previos
            anterior[i] = (coche.pasos, coche.en_pits)

    fabrica = partial(crear_coche, tipo, **ajustes)
    with patch.object(modulo_carrera, "Coches", fabrica):
        resultados, carrera = correr_heat(parrilla, cfg, avance=contar_boxes)
    servicios = [dato for coche in carrera.coches for dato in coche.servicios]
    if not servicios:
        raise AssertionError("El heat debe registrar al menos una parada.")
    if not secuencial and any(real != estimado for real, _, estimado in servicios):
        raise AssertionError("El estimado difiere de la duración medida.")
    duraciones = [real for real, _, _ in servicios]
    limpias = [real for real, reparacion, _ in servicios if not reparacion]
    resumen = {
        "media": float(np.mean(duraciones)),
        "p95": float(np.percentile(duraciones, 95)),
        "max": max(duraciones),
        "max_limpia": max(limpias),
        "servicio_total": sum(duraciones),
        "boxes_total": sum(pasos_boxes) * carrera.coches[0].DT,
        "paradas": len(duraciones),
        "finalistas": sum(r["estado"] == "Terminado" for r in resultados),
    }
    return resumen, servicios, pasos_boxes, resultados


def medir_estrategia():
    """Devuelve segundos medidos para comparar reparación, carga y cambio de llantas."""
    resultados = {}
    casos = (
        ("solo_llantas", 120.0, 0.0, 1.0, True),
        ("reparacion_y_llenado", 0.0, 1.0, 1.0, True),
        ("objetivo_mitad", 0.0, 0.0, 0.5, True),
        ("objetivo_lleno", 0.0, 0.0, 1.0, True),
        ("sin_llantas", 120.0, 0.0, 1.0, False),
    )
    for nombre, combustible, dano, objetivo, ruedas in casos:
        coche = Coches(gas_objetivo_frac=objetivo, cambio_ruedas=ruedas)
        coche.combustible = combustible
        coche.dano = dano
        estimado = coche.iniciar_parada()
        inicio = coche.pasos
        while coche.en_parada:
            coche._paso_parada()
        real = (coche.pasos - inicio) * coche.DT
        if real != estimado:
            raise AssertionError(f"{nombre}: estimado {estimado}, medido {real}")
        resultados[nombre] = real
    return resultados


def main():
    """Carga ReoxLab v5, compara ambos modelos y devuelve 0 si cumplen los criterios."""
    sys.path.insert(0, str(JUEGO / "src"))
    from autodromo.competicion import clasificar, correr_heat
    from autodromo.config import ConfigCarrera
    from autodromo.escuderia import Escuderia

    escuderia = Escuderia.cargar(JUEGO / "escuderias" / "ReoxLab")
    participantes = [
        {"escuderia": escuderia.nombre, "indice": i, "genoma": genoma}
        for i, genoma in enumerate(escuderia.mejores(20))
    ]
    cfg = ConfigCarrera(
        pista="monaco", formato="corto", semilla=42, semilla_clima=42,
        combustible_kg=120.0, pits_activo=True,
    )
    parrilla, _ = clasificar(participantes, cfg)
    print(f"Mónaco · ReoxLab v5 · {len(parrilla)}/{len(participantes)} clasificados", flush=True)
    viejo = medir_heat(correr_heat, parrilla, cfg, secuencial=True)
    nuevo = medir_heat(correr_heat, parrilla, cfg)
    repetido = medir_heat(correr_heat, parrilla, cfg)
    determinista = nuevo == repetido
    print("| Modelo | Media (s) | p95 (s) | Máx. (s) | Máx. limpia (s) | "
          "Servicio total (s) | Boxes totales (s) | Paradas | Finalistas |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for etiqueta, (r, _, _, _) in (("Secuencial", viejo), ("Paralelo", nuevo),
                                    ("Paralelo (repetición)", repetido)):
        print(f"| {etiqueta} | {r['media']:.4f} | {r['p95']:.4f} | {r['max']:.4f} | "
              f"{r['max_limpia']:.4f} | {r['servicio_total']:.4f} | "
              f"{r['boxes_total']:.4f} | {r['paradas']} | {r['finalistas']} |")
    estrategia = medir_estrategia()
    print(f"Estrategia medida (s): {estrategia}")
    r = nuevo[0]
    umbral = math.ceil(r["p95"] + 1.0)
    cumple = (
        determinista and r["media"] <= 4.0 and r["p95"] <= 5.0 and r["max_limpia"] <= 5.0
        and estrategia["reparacion_y_llenado"] - estrategia["solo_llantas"] >= 1.0
        and estrategia["objetivo_lleno"] > estrategia["objetivo_mitad"]
    )
    print(f"Determinismo: {'idéntico' if determinista else 'divergente'}.")
    print(f"Umbral de mucho tiempo en pits: {umbral} s por parada "
          f"(p95 {r['p95']:.4f} s + 1 s, redondeado hacia arriba).")
    print(f"Veredicto: {'cumple' if cumple else 'no cumple'}.")
    return 0 if cumple else 1


if __name__ == "__main__":
    sys.exit(main())
