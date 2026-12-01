#!/bin/bash
# Cadena del curriculo escalonado A->B->C + exportacion v5 (fase 3).
# Se detiene en la primera etapa que falle (exit 1 con marca en el log).
# Uso: nohup bash /home/rixuko/fase2/runs/curriculo-run.sh >/dev/null 2>&1 &
set -u
cd /home/rixuko/fase2/neuro-engine
export PYTHONPATH=src
PY=/home/rixuko/venvs/neuro-hal/bin/python
SALIDA=/home/rixuko/fase2/runs/curriculo
LOG=/home/rixuko/fase2/runs/curriculo.log
{
echo "INICIO $(date -Is)"
$PY -m neuro_engine.entrenar_curriculo --etapa A --salida "$SALIDA" || { echo "FALLO-ETAPA-A"; exit 1; }
$PY -m neuro_engine.entrenar_curriculo --etapa B --salida "$SALIDA" --resume "$SALIDA/checkpoint-gen-006" || { echo "FALLO-ETAPA-B"; exit 1; }
$PY -m neuro_engine.entrenar_curriculo --etapa C --salida "$SALIDA" --resume "$SALIDA/checkpoint-gen-012" || { echo "FALLO-ETAPA-C"; exit 1; }
$PY -m neuro_engine.entrenar_curriculo --exportar --salida /home/rixuko/fase2/runs/ReoxLab-v5 --resume "$SALIDA/checkpoint-gen-018" || { echo "FALLO-EXPORTAR"; exit 1; }
echo "TERMINADO-0 $(date -Is)"
} >> "$LOG" 2>&1
