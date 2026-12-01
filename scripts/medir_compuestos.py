"""Mide compuestos en Mónaco con el autopiloto determinista de tests/test_pits.py.

La carrera usa el servicio por defecto. La sonda de desgaste permite repostar
con las mismas llantas hasta el primer cruce del umbral W < 0.6.
"""

import argparse
import json
import math

from neuro_engine.ambientes.coches import Coches
from neuro_engine.hiperparametros import COMPUESTOS, Hiperparametros, HiperparametrosPits
from neuro_engine.pista import pista_monaco


def accion_autopiloto(env: Coches) -> tuple[float, float]:
    """Persecución pura a la línea central + velocidad limitada por curvatura.

    Mira un punto 10 m por delante sobre la línea central y limita la
    velocidad por la curvatura MÁXIMA muestreada cada 5 m hasta 40 m por
    delante (v = 0.75 * sqrt(a_lat_max * mu_ef / kappa)). El muestreo por
    máximo (no una sola ventana 5-25 m, que promedia y subestima las
    curvas cerradas de Mónaco) es lo que evita que el autopiloto se salga
    en Casino/Massenet. En pits no se usa: el propio ambiente toma el
    control del auto.
    """
    L = env.pista.longitud_total
    s = env._s_ultimo
    x_obj, y_obj, _ = env.pista.punto_en((s + 10.0) % L)
    deseado = math.atan2(y_obj - env.y, x_obj - env.x)
    err = (deseado - env.rumbo + math.pi) % (2.0 * math.pi) - math.pi
    steer = max(-1.0, min(1.0, 2.5 * err))
    kappa_max = 0.0
    for d in range(5, 41, 5):
        _, _, a1 = env.pista.punto_en((s + float(d)) % L)
        _, _, a2 = env.pista.punto_en((s + float(d) + 5.0) % L)
        giro = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
        kappa_max = max(kappa_max, abs(giro) / 5.0)
    if kappa_max > 1e-4:
        v_curva = 0.75 * math.sqrt(
            env.a_lat_max * env.mu_efectivo() / kappa_max
        )
    else:
        v_curva = env.v_max
    return steer, min(env.v_max, v_curva)


def medir(compuesto: str, semilla: int, *, sonda: bool) -> dict:
    """Simula el compuesto y la semilla dados y devuelve métricas de carrera o desgaste.

    La sonda conserva las llantas al repostar y mide el primer cruce en vueltas
    fraccionarias de progreso. La carrera mide diez vueltas y los segundos
    acumulados en el carril, incluido el servicio inmóvil.
    """
    pits = HiperparametrosPits(
        compuesto_inicial=compuesto, plan_compuestos=(compuesto,), cambio_ruedas=not sonda,
    )
    coche = Coches(
        pista=pista_monaco(), F_max=120.0, pits_activo=True, max_pasos=400_000,
        **Hiperparametros(pits=pits).a_kwargs_coches(),
    )
    coche.reset(seed=semilla)
    tiempos_vuelta = []
    ultimo_cruce = 0
    pasos_boxes = 0
    suma_v = 0.0
    while not coche.terminado():
        vueltas_antes = coche.vueltas
        estaba_en_pits = coche.en_pits
        coche.paso(accion_autopiloto(coche))
        pasos_boxes += estaba_en_pits or coche.en_pits
        suma_v += coche.v
        if sonda and coche.desgaste < coche.pit_umbral_desgaste:
            return {"stint_vueltas": coche.s_total / coche.pista.longitud_total}
        if coche.vueltas > vueltas_antes:
            tiempos_vuelta.append((coche.pasos - ultimo_cruce) * coche.DT)
            ultimo_cruce = coche.pasos
        if not sonda and coche.vueltas == 10:
            return {
                "mejor_vuelta_s": min(tiempos_vuelta),
                "velocidad_media_kmh": 3.6 * suma_v / coche.pasos,
                "paradas": coche.paradas_pits,
                "boxes_s": pasos_boxes * coche.DT,
                "servicio_s": coche.tiempo_paradas,
            }
    raise RuntimeError(f"{compuesto}: prueba inconclusa. {coche.telemetria()}")


def main() -> None:
    """Lee la semilla de CLI, verifica dos repeticiones y escribe las métricas JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    resultados = {}
    for compuesto in COMPUESTOS:
        repeticiones = [
            {**medir(compuesto, args.semilla, sonda=False),
             **medir(compuesto, args.semilla, sonda=True)}
            for _ in range(2)
        ]
        if repeticiones[0] != repeticiones[1]:
            raise RuntimeError(f"Las dos repeticiones difieren para {compuesto}.")
        resultados[compuesto] = repeticiones[0]
    print(json.dumps({"semilla": args.semilla, "repeticiones": 2, "resultados": resultados}, indent=2))


if __name__ == "__main__":
    main()
