#!/bin/bash
# Retoma del curriculo escalonado tras la pausa cancelada (22:15).
# B desde checkpoint-gen-011 (queda gen 11), C desde gen-012, exportacion v5.
# Se detiene en la primera etapa que falle (exit 1 con marca en el log).
set -u
cd /home/rixuko/fase2/neuro-engine
export PYTHONPATH=src
PY=/home/rixuko/venvs/neuro-hal/bin/python
SALIDA=/home/rixuko/fase2/runs/curriculo
LOG=/home/rixuko/fase2/runs/curriculo.log
{
echo "RETOMA $(date -Is)"
$PY -m neuro_engine.entrenar_curriculo --etapa B --salida "$SALIDA" --resume "$SALIDA/checkpoint-gen-011" || { echo "FALLO-ETAPA-B-RETOMA"; exit 1; }
$PY -m neuro_engine.entrenar_curriculo --etapa C --salida "$SALIDA" --resume "$SALIDA/checkpoint-gen-012" || { echo "FALLO-ETAPA-C"; exit 1; }
$PY -m neuro_engine.entrenar_curriculo --exportar --salida /home/rixuko/fase2/runs/ReoxLab-v5 --resume "$SALIDA/checkpoint-gen-018" || { echo "FALLO-EXPORTAR"; exit 1; }
echo "TERMINADO-0 $(date -Is)"
} >> "$LOG" 2>&1
