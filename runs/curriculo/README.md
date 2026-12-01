# Curriculo escalonado, fase 3 (ReoxLab v5 en curso)

Entrenamiento del curriculo escalonado A/B/C (heats 5 -> 10 -> 20,
max_pasos 9000/12000/18000, aptitud promediada en 2/2/3 heats),
Mónaco, semilla 42, pits y daño ON, 120 kg. Siembra desde la
escudería ReoxLab v4 (100 genomas + 100 mutantes sigma 0.05).
Especificación: docs/spec-curriculo-escalonado.md.
Implementación: src/neuro_engine/entrenamiento_curriculo.py
y src/neuro_engine/entrenar_curriculo.py.

## Estado al commitear este snapshot (2026-11-30 ~22:16)

- Etapa A completa (gens 0-5): mejor 4451.92, 140 supervivientes.
- Etapa B en curso (gens 6-11): mejor de etapa 6957.50 (gen 8);
  último checkpoint aquí: gen-011 (gen 10: max 5030.99, media 1672.24,
  147 supervivientes).
- El entrenamiento corre en HAL (runs/curriculo.log, cadena
  curriculo-run-resume.sh) y retomará la etapa C (gens 12-17) y la
  exportación v5 al terminar B. Los checkpoints gen-012..018 y la
  exportación se commitean al terminar.
- El log registra una pausa falsa a las 22:14 (orden de escala real)
  y su corrección a las 22:15 (la física NO se reescala): la gen 11
  se recalculó desde el estado guardado en checkpoint-gen-011, sin
  pérdida de población. La línea FALLO-ETAPA-B es el SIGTERM de esa
  pausa, no un error del entrenamiento.

## Archivos

- checkpoint-gen-NNN.json/.npz: población y estado aleatorio tras la
  generación NNN-1 (formato de fase 2 + meta fase=3, etapa, tam_heat,
  n_evaluaciones, max_pasos).
- curriculo.log: log completo de las tres etapas + retoma.
- curriculo-run.sh: cadena original A->B->C+exportación (HAL).
- curriculo-run-resume.sh: retoma B(desde gen-011)->C+exportación (HAL).

## Actualización 23:25 — entrenamiento COMPLETO (TERMINADO-0)

- Etapa B completa (gens 6-11): mejor 6957.50, 146 supervivientes.
- Etapa C completa (gens 12-17): mejor 7142.28, 176 supervivientes;
  media por generación 1869.52 -> 1998.97 -> 2177.50 -> 2419.59 ->
  2673.78 -> 2907.41.
- Exportación ReoxLab v5: runs/ReoxLab-v5 en HAL
  (genomas.npz + escuderia.json, mejor aptitud de selección 3173.83,
  18 generaciones). La escudería v5 se verifica en Magi contra el
  heat oficial antes de publicarla en el juego.
- Interrupción 22:14-22:16: falsa alarma de reescalado de física,
  cancelada a las 22:15; la gen 11 se recalculó desde checkpoint-gen-011.
