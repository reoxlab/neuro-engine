# Estudio Optuna del motor

| Fase | Trial | Estado | Objetivo | Duración (s) |
|---|---|---|---|---|
| 1 | 0 | COMPLETE | 391.468069 | 361.76 |
| 1 | 1 | COMPLETE | 444.510441 | 609.03 |
| 1 | 2 | COMPLETE | 492.514067 | 270.60 |
| 1 | 3 | COMPLETE | 527.168666 | 667.72 |
| 1 | 4 | COMPLETE | 520.537379 | 595.39 |
| 1 | 5 | COMPLETE | 455.565955 | 1104.70 |
| 1 | 6 | COMPLETE | 317.919227 | 841.76 |
| 1 | 7 | COMPLETE | 558.262024 | 921.41 |
| 1 | 8 | COMPLETE | 357.250460 | 284.42 |
| 1 | 9 | COMPLETE | 476.317469 | 548.04 |
| 1 | 10 | COMPLETE | 531.760299 | 472.52 |
| 1 | 11 | COMPLETE | 545.716308 | 778.11 |
| 1 | 12 | COMPLETE | 598.160329 | 791.91 |
| 1 | 13 | COMPLETE | 571.900200 | 841.79 |
| 1 | 14 | COMPLETE | 557.973993 | 980.17 |
| 1 | 15 | COMPLETE | 593.410127 | 890.55 |
| 1 | 16 | COMPLETE | 561.100282 | 1039.18 |
| 1 | 17 | COMPLETE | 539.778705 | 835.86 |
| 1 | 18 | COMPLETE | 591.637235 | 721.19 |
| 1 | 19 | COMPLETE | 553.015913 | 1018.75 |
| 1 | 20 | COMPLETE | 544.319570 | 884.98 |
| 1 | 21 | COMPLETE | 588.336203 | 818.37 |
| 1 | 22 | COMPLETE | 593.703199 | 974.67 |
| 1 | 23 | COMPLETE | 563.323418 | 895.80 |
| 2 | 0 | COMPLETE | 3000.128785 | 2705.83 |
| 2 | 1 | COMPLETE | 2119.797385 | 2533.44 |
| 2 | 2 | COMPLETE | 4592.399267 | 3507.43 |
| 2 | 3 | COMPLETE | 3187.074609 | 2562.12 |
| 2 | 4 | COMPLETE | 2260.300115 | 2075.99 |
| 2 | 5 | COMPLETE | 3212.813002 | 2840.00 |
| 2 | 6 | COMPLETE | 1897.685164 | 2178.05 |
| 2 | 7 | COMPLETE | 6500.426370 | 3145.90 |
| 2 | 8 | COMPLETE | 2070.470211 | 2437.77 |
| 2 | 9 | COMPLETE | 4440.086964 | 3939.37 |
| 2 | 10 | COMPLETE | 2590.804328 | 2083.44 |
| 2 | 11 | COMPLETE | 3635.122303 | 4441.31 |

## Confirmación en pista

| Trial | Pista | Genomas con ≥1 vuelta | Aptitud media | Mejor aptitud |
|---|---|---|---|---|
| 7 | monaco | 86 | 822.93 | 2762.51 |
| 7 | spa | 19 | 630.58 | 2340.07 |
| 7 | silverstone | 31 | 625.73 | 2344.19 |
| 2 | monaco | 82 | 741.86 | 2894.85 |
| 2 | spa | 16 | 661.02 | 6088.08 |
| 2 | silverstone | 32 | 579.09 | 2337.02 |
| 9 | monaco | 78 | 802.75 | 2899.69 |
| 9 | spa | 14 | 601.28 | 2446.53 |
| 9 | silverstone | 40 | 633.09 | 2464.04 |

En la reevaluación v4 en Mónaco, 61 de 200 genomas completaron al menos una vuelta. La mejor aptitud fue 3466.43.

En el formato corto del juego, 4 autos completaron las 10 vueltas.

El trial 7 obtuvo la mayor aptitud media entre pistas.

```json
{
  "engine": {
    "tam_poblacion": 189,
    "p_mut": 0.5037730569308448,
    "sigma_ini": 0.3823578083758222,
    "sigma_fin": 0.14297139859382033,
    "decaimiento": "lineal",
    "torneo_k": 8,
    "n_elites": 2,
    "n_exploradores": 3,
    "sigma_explorador": 0.9572945172741865,
    "escala_ini": 0.6838380332992077,
    "n_oculta": 6,
    "coef_a": 1.0,
    "coef_b": 46.484882617128655,
    "coef_c": 404.06018978220845,
    "coef_d": 95.01056347656352,
    "bonus_vuelta": 871.4605901877177,
    "stall_pasos": 394,
    "stall_avance_min": 2.4238596613280707
  },
  "pits": {
    "pit_umbral_desgaste": 0.7822032461394688,
    "pit_consumo_vuelta": 18.731401177720716,
    "pit_margen_combustible": 13.388384977349666,
    "d_umbral_parada": 0.7157368967662603,
    "pit_ventana_decision": 124.96722017132812,
    "gas_objetivo_frac": 0.9480456499617467,
    "cambio_ruedas": true,
    "reparar_en_parada": false
  },
  "sesion": {
    "pista": "monaco",
    "generaciones": 6,
    "semilla": 42,
    "tam_heat": 18,
    "max_pasos": 10747
  }
}
```
