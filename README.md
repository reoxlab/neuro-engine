# neuro-engine

Motor compartido de neuroevolución en Python + Numba para la serie de
Reox Lab: una población de agentes controlados por redes neuronales
pequeñas aprende sin gradientes — en cada generación se quedan los
mejores y el resto son copias con pequeños cambios (mutación). Con
semilla fija para reproducibilidad.

> **English summary.** Shared neuroevolution engine (Python + Numba)
> for the Reox Lab series: a population of agents driven by tiny
> neural networks learns without gradients — each generation keeps the
> best and the rest are mutated copies, with a fixed seed for
> reproducibility. One engine, five environments: cars on a track,
> landing rockets, flappy-style flyers, Snake, and meteor-dodging
> ships. Headless simulation (no rendering): it produces fitness,
> telemetry and trajectories as JSON; video comes later from the logs.
> MIT licensed.

## La serie

| # | Proyecto | Red | Entorno |
|---|----------|-----|---------|
| 1 | Coches (`coches`) | 13→6→2 = 98 (v4) | Pista 2D con curva rápida y horquilla de 180°, viento, reversa y tráfico |
| 2 | Cohetes (`cohetes`) | 7→8→2 = 82 | Aterrizaje vertical (gravedad, empuje, giro, combustible) |
| 3 | Voladores (`voladores`) | 6→6→1 = 49 | 100 columnas con huecos, estilo Flappy |
| 4 | Serpientes (`serpientes`) | 10→8→4 = 124 | Tablero 10×10, manzanas, hambre |
| 5 | Naves (`naves`) | 7→6→3 = 69 | Lluvia de meteoritos que acelera cada 5 s |

Los cinco ambientes comparten el mismo motor; solo cambia la física
y los sensores. La pista por defecto de coches es un diseño **propio**
(curva rápida abierta + horquilla cerrada de 180°, 411.04 m), **no**
un trazado real de F1. El motor soporta cargar una polilínea central
desde JSON o CSV para meter un circuito real después
(`Pista.cargar_json` / `Pista.cargar_csv`).

## Instalación

```bash
git clone <repo> neuro-engine
cd neuro-engine
pip install -e .          # requiere Python >= 3.11, numpy, numba
```

## Uso

Entrenamiento completo de coches (200 coches, 27 generaciones,
semilla fija):

```bash
PYTHONPATH=src python -m neuro_engine.entrenar \
  --ambiente coches --poblacion 200 --generaciones 27 \
  --semilla 42 --max-pasos 1500 --salida runs/coches-200-g27-s42
```

Prueba rápida (smoke test, 20 coches, 5 generaciones):

```bash
PYTHONPATH=src python -m neuro_engine.entrenar \
  --ambiente coches --poblacion 20 --generaciones 5 \
  --semilla 123 --max-pasos 600
```

Otros ambientes: `--ambiente cohetes|voladores|serpientes|naves`.
Si se omite `--max-pasos`, se usa el límite por defecto de cada ambiente
(`coches`: 1500, `cohetes`: 1800, `voladores`: 17000, `serpientes`: 2000,
`naves`: 3600).
Más opciones: `--checkpoint-cada N` (guarda población + RNG + configuración
evolutiva cada N generaciones en `--salida`),
`--resume runs/.../checkpoint-gen-009` (continúa desde un checkpoint
restaurando la configuración, `max_pasos` y semilla guardados, con aviso
si algún flag CLI difiere; `--generaciones` mayor que el total guardado se
acepta como extensión explícita), `--trayectoria` (guarda la trayectoria
del mejor), `--p-mut`, `--sigma-ini`, `--sigma-fin`, `--elites`,
`--torneo`. El log `log.json` guarda la curva de aptitud por generación
(máx/media/mediana/mín/desviación) y la telemetría del mejor de cada
generación.

## Pruebas

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

122 pruebas (biblioteca estándar, sin pytest): forward de la red con
valores calculados a mano, conteo exacto de parámetros de las cinco
arquitecturas, ray casting con geometría conocida, elitismo/torneo/
mutación/checkpoints, determinismo bit a bit y smoke run del ciclo
completo en coches. **Resultado: 122/122 en ~5 s** (Magi, Python 3.11.11, numba 0.68.1).

## Resultado del entrenamiento de coches (semilla 42)

200 coches, 27 generaciones, 1500 pasos por episodio (25 s), 176 s
en CPU. La aptitud es avance en metros sobre la pista + 500 por
vuelta completada (pista: 411.04 m).

| Gen | Máx | Media | Mediana |
|----:|----:|------:|--------:|
| 0 | 318.8 | 32.1 | 6.6 |
| 1 | 399.8 | 103.1 | 43.6 |
| 2 | 409.1 | 182.8 | 192.3 |
| 3 | 971.2 | 279.0 | 280.4 |
| 7 | 1044.7 | 690.1 | 931.4 |
| 13 | 1071.2 | 890.5 | 1054.0 |
| 26 | 1101.8 | 996.1 | 1097.3 |

Generación 1 choca casi de inmediato; en la generación 3 aparece la
primera vuelta completa; hacia la generación 26 la mediana ya
completa más de una vuelta. El mejor coche final: aptitud 1101.8,
v_max 24.7 m/s, t_aceleración (0→v_max) 1.8 s, 1 vuelta + 46% de la
segunda, sin chocar. La misma semilla reproduce el mismo resultado
(verificado con una segunda corrida completa: curvas idénticas).

## Cómo funciona

- **Red**: genoma = arreglo plano de flotantes; forward compilado con
  Numba (`@njit`, sin `parallel` para mantener determinismo).
  Activaciones configurables por capa (tanh, sigmoid, lineal). La
  salida de acciones discretas se resuelve por argmax fuera del
  forward; las salidas mixtas (dirección tanh + velocidad sigmoid) se
  convierten en `accion_desde_salida` de cada ambiente.
- **Evolución**: elitismo top-k (por defecto 4) + selección por torneo
  (k=4) + mutación gaussiana por gen (p_mut 0.35) con sigma
  decreciente (0.25 → 0.05) y 1–2 mutantes de exploración amplia por
  generación. Sin cruce: en redes densas pequeñas, cruzar pesos
  mezcla permutaciones ocultas incompatibles. Checkpoints `.npz` +
  `.json` con población, generación y estado del RNG.
- **Rayos**: intersección exacta rayo-vs-segmento (y rayo-vs-círculo
  en naves) compilada con Numba, una pasada, hasta R_max.
- **Física del coche**: modelo cinemático con límite de adherencia
  lateral (|θ̇| ≤ min(ω_max, a_lat_max / max(v, ε)), θ̇ ∝ v a baja
  velocidad), inercia de primer orden hacia la velocidad objetivo,
  dt = 1/60 fijo, stall timeout. La aptitud es avance monótono
  proyectado sobre la línea central (arc-length), nunca distancia
  recorrida bruta.
- **Telemetría**: por individuo y generación: aptitud, v_max,
  t_aceleración, t_frenada, progreso, pasos. La simulación no
  renderiza: produce trayectorias y logs JSON.

## Estructura

```
src/neuro_engine/
  red.py          red feedforward de genoma plano (Numba)
  rayos.py        intersección rayo-segmento / rayo-círculo (Numba)
  evolucion.py    población, torneo, mutación, checkpoints
  ambiente.py     interfaz base de ambiente
  pista.py        circuito cerrado (centro + semiancho), JSON/CSV
  entrenar.py     entrenador genérico por CLI
  ambientes/
    coches.py cohetes.py voladores.py serpientes.py naves.py
tests/           122 pruebas unittest
docs/            notas de diseño
runs/            logs y checkpoints (ignorado por git)
```

## Estado

Los cinco ambientes están implementados y con smoke test (ninguno es
stub). El grafo de dependencias y el espejo a GitHub quedan fuera de
este repo: el canónico es el Gitea local; GitHub será solo espejo.

## Licencia

MIT — ver `LICENSE`. Copyright (c) 2026 Francisco Peña Gallardo.
