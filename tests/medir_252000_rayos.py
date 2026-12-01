# Medición reproducible: sphere tracing vs intersección directa.
# Protocolo de la revisión independiente de sphere tracing (2026-11-30):
# 25 pistas (24 F1 + defecto) x 1500 orígenes x 7 rayos = 262500 rayos
# (252000 solo F1). Orígenes: s uniforme, lateral uniforme en
# ±0.9*semiancho, rumbo = tangente ± 0.3 rad; r_max = 3.5*2*semiancho;
# semilla fija 20261130. Resultado medido 2026-11-30 (revisión y
# re-reproducción por Rixuko): máx |Δ| = 7.6e-13 m, 209361/262500 rayos
# difieren en algo, 0 con |Δ| > 1e-9, fallbacks 294 (0.112 %),
# pasos/rayo 10.11. Uso: desde la raíz del repo,
# PYTHONPATH=src python tests/medir_252000_rayos.py (env intel-python).
# No lo ejecuta la suite: tarda ~1-2 min.

import math
import time

import numpy as np

from neuro_engine.pista import pista_por_defecto
from neuro_engine.registro_pistas import ORDEN_CALENDARIO, pista_por_nombre
from neuro_engine.rayos import rayos_distancia, rayos_sphere_tracing

# Ángulos de los 7 rayos (los de Coches.angulos_rayos_rad).
ANGULOS = np.deg2rad(np.array([-85.0, -50.0, -22.0, 0.0, 22.0, 50.0, 85.0]))


def medir_una_pista(pista, n_origenes=1500, semilla=20261130):
    # Genera orígenes realistas en `pista` y compara sphere vs directa.
    # Devuelve (n_rayos, max|Δ|, nº con Δ>0, nº con Δ>1e-9, fallbacks, pasos).
    muros = pista.muros()
    semi = pista.semiancho
    r_max = 3.5 * 2.0 * semi
    rng = np.random.default_rng(semilla)
    ss = rng.uniform(0.0, pista.longitud_total, size=n_origenes)
    lats = rng.uniform(-0.9 * semi, 0.9 * semi, size=n_origenes)
    desvs = rng.uniform(-0.3, 0.3, size=n_origenes)
    ox = np.empty(n_origenes)
    oy = np.empty(n_origenes)
    rumbos = np.empty(n_origenes)
    for k in range(n_origenes):
        px, py, tang = pista.punto_en(float(ss[k]))
        nx, ny = -math.sin(tang), math.cos(tang)
        ox[k] = px + lats[k] * nx
        oy[k] = py + lats[k] * ny
        rumbos[k] = tang + desvs[k]
    mx = 0.0
    fb = 0
    ps = 0
    nd = 0
    nd9 = 0
    for k in range(n_origenes):
        stats = {}
        d_st = rayos_sphere_tracing(
            ox[k], oy[k], rumbos[k] + ANGULOS,
            pista.centro, pista.sdf_margen, muros, r_max, stats=stats,
        )
        d_di = rayos_distancia(
            ox[k], oy[k], rumbos[k] + ANGULOS, muros, r_max
        )
        dif = np.abs(d_st - d_di)
        mx = max(mx, float(dif.max()))
        nd += int((dif > 0).sum())
        nd9 += int((dif > 1e-9).sum())
        fb += stats["fallbacks"]
        ps += stats["pasos"]
    return n_origenes * 7, mx, nd, nd9, fb, ps


def main():
    # Recorre las 25 pistas, calienta el JIT fuera de la medición y
    # resume los totales. Imprime una línea por pista y el TOTAL.
    pistas = [("defecto", pista_por_defecto())]
    for nombre in ORDEN_CALENDARIO:
        pistas.append((nombre, pista_por_nombre(nombre)))
    p0 = pista_por_nombre("monaco")
    m0 = p0.muros()
    rayos_sphere_tracing(0.0, 0.0, ANGULOS, p0.centro, p0.sdf_margen, m0, 35.0)
    rayos_distancia(0.0, 0.0, ANGULOS, m0, 35.0)
    tot_rayos = 0
    tot_fb = 0
    tot_pasos = 0
    max_dif = 0.0
    n_dif_pos = 0
    n_dif_1e9 = 0
    t0 = time.perf_counter()
    for nombre, pista in pistas:
        n_rayos, mx, nd, nd9, fb, ps = medir_una_pista(pista)
        tot_rayos += n_rayos
        tot_fb += fb
        tot_pasos += ps
        max_dif = max(max_dif, mx)
        n_dif_pos += nd
        n_dif_1e9 += nd9
        print(
            f"{nombre:14s} max|d|={mx:.3e} dif>0:{nd} dif>1e-9:{nd9} "
            f"fb={fb} ({100.0*fb/n_rayos:.3f}%) pasos/rayo={ps/n_rayos:.2f}"
        )
    print(
        f"TOTAL rayos={tot_rayos} max|d|={max_dif:.3e} dif>0:{n_dif_pos} "
        f"dif>1e-9:{n_dif_1e9} fb={tot_fb} ({100.0*tot_fb/tot_rayos:.4f}%) "
        f"pasos/rayo={tot_pasos/tot_rayos:.2f} "
        f"({time.perf_counter()-t0:.1f} s)"
    )


if __name__ == "__main__":
    main()
