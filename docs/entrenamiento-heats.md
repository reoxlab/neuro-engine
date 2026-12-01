# Currículo de entrenamiento en Mónaco

Desde la raíz de `neuro-engine`, ejecuta la fase de fantasmas con 100
genomas ReoxLab y 100 mutantes. Ajusta la ruta de la escudería si su ubicación
difiere.

```bash
PYTHONPATH=src python -m neuro_engine.entrenar_heats --fase 1 \
  --semillas ../autodromo/escuderias/ReoxLab/genomas.npz --salida runs/heats-v4
```

Después de las cinco generaciones de fantasmas, continúa durante 12
generaciones con contactos entre autos. El número de generaciones de esta
fase se puede ajustar con `--generaciones` al iniciarla.

```bash
PYTHONPATH=src python -m neuro_engine.entrenar_heats --fase 2 \
  --resume runs/heats-v4/checkpoint-gen-005 --salida runs/heats-v4
```

El checkpoint guarda la población para la siguiente evaluación. Para
reanudar una fase interrumpida, pasa la misma fase y la ruta base de su
último checkpoint con `--resume`. El límite de pasos, la semilla y el
calendario de mutación se recuperan del checkpoint.
