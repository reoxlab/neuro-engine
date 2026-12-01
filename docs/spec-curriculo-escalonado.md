# Spec — Currículo escalonado con tráfico y daño (fase 3)

## Problema y diagnóstico

La fase 2 evaluó cada genoma en un solo heat de 20 autos. La aptitud
obtenida dependía del grupo y de la posición de salida. La aptitud media
pasó de 775.81 en la primera generación con colisiones a 740.84 en la
última, con valores entre 435.54 y 775.81 durante esas 12 generaciones.
En la reevaluación con partición fija del checkpoint 011, 0 de 200 autos
alcanzaron activos el límite de 6000 pasos y se registraron 6.29 choques
por auto en promedio.

La fase 1 usó cinco generaciones con fantasmas y alcanzó una aptitud
máxima de 6190.76. La escudería resultante de la fase 2
alcanzó 3466.43 al reevaluar la población final. En el heat oficial se
clasificaron 15 autos y terminaron los índices 17, 10, 5 y 19 de
ReoxLab v4, con tiempos de 382.22, 386.73, 394.72 y 411.40 s,
respectivamente.

## Diseño por etapas

La Tabla 1 fija el tamaño de los heats, el límite de pasos y el número
de evaluaciones de cada individuo. Se mantienen los contactos entre
autos desde A. Se usa Mónaco por el camino escalar, con semillas 42
para la carrera y el clima, pits activos, daño y 120 kg de combustible.
La observación v4 conserva 13 entradas y la red 13→6→2 tiene 98 parámetros.

**Tabla 1. Configuración de la fase 3.**

| Etapa | Autos por heat | Generaciones | Máximo de pasos | Vueltas aproximadas | Evaluaciones por individuo |
|---|---:|---:|---:|---:|---:|
| A | 5 | 6 | 9000 | 4.5 | 2 |
| B | 10 | 6 | 12000 | 6 | 2 |
| C | 20 | 6 | 18000 | 9 | 3 |

Se generan 80, 40 y 30 heats por generación en A, B y C,
respectivamente. Cada repetición permuta los 200 índices mediante
`SeedSequence([semilla, generacion, repeticion])`. Se divide la
permutación en grupos consecutivos y se usa su orden para la parrilla.
Cada individuo aparece una vez en cada repetición. Se promedian las
aptitudes en el orden de las repeticiones. Los sorteos son independientes
y pueden compartir rivales.

Se conserva la aptitud de fase 2.

`F = s_total + bonus_vuelta·vueltas + 25·adelantamientos − 50·n_choques`

Aquí `s_total` es el progreso acumulado, `bonus_vuelta` es el premio
de `Coches` por vuelta, `vueltas` es la cantidad de vueltas completas,
`adelantamientos` cuenta las mejoras de puesto y `n_choques` cuenta
los contactos penalizados por el motor. Francisco fija los coeficientes
definitivos.

## Siembra y mutación

Se cargan los 100 genomas v4 de
`../autodromo/escuderias/ReoxLab/genomas.npz`. Con semilla 42 se
generan otros 100 mediante muestreo de padres con reemplazo y ruido
gaussiano de desviación estándar 0.05. Se verifica por igualdad exacta
la presencia de los cuatro finalistas y se escribe su aptitud media en
el log y el checkpoint correspondientes a la generación 0.

Se reutiliza `ConfigEvolucion` de fase 2 con población de 200, cuatro
élites, torneo de cuatro, probabilidad de mutación por gen de 0.35,
dos exploradores con desviación estándar 0.5 y escala inicial 0.7.
La desviación estándar ordinaria decae linealmente de 0.25 a 0.05
sobre las generaciones globales 0 a 17. Una corrida acortada para pruebas
mantiene el denominador de 18 generaciones y continúa el índice global
desde el checkpoint.

## Checkpoints y ejecución

```bash
python -m neuro_engine.entrenar_curriculo --etapa A --salida runs/curriculo
python -m neuro_engine.entrenar_curriculo --etapa B --salida runs/curriculo --resume runs/curriculo/checkpoint-gen-006
python -m neuro_engine.entrenar_curriculo --etapa C --salida runs/curriculo --resume runs/curriculo/checkpoint-gen-012
```

Después de cada evaluación se guarda la población siguiente y el estado
del generador en el formato JSON y NPZ de fase 2. Los metadatos registran
`fase=3`, los índices inicial y final de la etapa, `etapa`, `tam_heat`,
`n_evaluaciones`, `max_pasos` y el máximo acumulado de la etapa. El
resumen cuenta en la última generación a cada individuo con una vuelta
completa en al menos uno de sus heats.

Se reanuda la misma etapa con un checkpoint intermedio. Para avanzar
de etapa se requiere su checkpoint de cierre. La duración se fija al
iniciar la etapa. `--generaciones` admite un valor de 1 a 6 para
pruebas. `--semilla` vale 42 por defecto y, al reanudar, se conserva
la semilla guardada.

Como siembra alternativa se puede iniciar A con
`--resume /home/rixuko/fase2/runs/fase2/checkpoint-gen-017`. Se conserva
la población y el estado aleatorio del checkpoint de fase 2, y se inicia
el índice de fase 3 en 0. Los cuatro finalistas ocupan en ese caso los
índices 47, 72, 68 y 7 de la población.

## Exportación de ReoxLab v5

El procedimiento de la v4 reevalúa toda la población del checkpoint
final en heats de 20, con colisiones, 6000 pasos y
`SeedSequence([42, 999])`. Se aplica `np.argsort(-aptitudes)[:100]`
y se guardan los 100 genomas y sus aptitudes en ese orden. La exportación
de la v5 usa esa misma prueba de selección, con el checkpoint de cierre
de C como población de entrada. Al repetir la evaluación del checkpoint
017 de fase 2 se recuperaron bit a bit los 100 genomas y sus aptitudes,
con máximo 3466.4256624658838 y media poblacional 893.4026089399517.

```bash
python -m neuro_engine.entrenar_curriculo --exportar --salida runs/ReoxLab-v5 --resume runs/curriculo/checkpoint-gen-018
```

Se escriben `genomas.npz` y `escuderia.json` en un directorio nuevo.
La exportación completa se ejecutará después del entrenamiento.

## Coste medido

Se cronometró un heat escalar por etapa en Magi (Intel Core i7-7700)
después de calentar la compilación de Numba. Se usó la población sembrada
desde ReoxLab v4 y la primera repetición de las generaciones 0, 6 y 12.
En A se midió el segundo heat para alcanzar los 9000 pasos. En B y C se
midió el primer heat de la partición correspondiente.

**Tabla 2. Tiempo de pared y estimación para 200 individuos.**

| Etapa | Pasos ejecutados | s/heat | Heats/generación | min/generación | min/etapa |
|---|---:|---:|---:|---:|---:|
| A | 9000 | 3.06 | 80 | 4.08 | 24.48 |
| B | 12000 | 7.96 | 40 | 5.31 | 31.83 |
| C | 18000 | 16.70 | 30 | 8.35 | 50.09 |

La Tabla 2 extrapola el tiempo de un heat por el número de heats de
cada generación y por seis generaciones por etapa. La suma es 106.40
minutos. Las tres estimaciones por etapa quedan por debajo de 60
minutos. El tiempo efectivo depende de cuántos autos sigan activos a
lo largo del episodio.

## Paquete y commit

Se entrega un paquete del motor en `dev` con el evaluador reutilizado,
el currículo, la interfaz de línea de comandos, la exportación y sus
pruebas. El mensaje de commit es
`Curriculo escalonado A/B/C: heats 5->10->20, aptitud promediada, siembra v4`.
La verificación del paquete incluye la suite completa del motor y la
comparación de la selección con el archivo de ReoxLab v4.
