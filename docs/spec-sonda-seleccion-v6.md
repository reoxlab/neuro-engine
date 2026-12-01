# Spec — Sonda de selección v6 (multi-heat de largo horizonte)

## 1. Problema y diagnóstico: el caso idx 0

La exportación de la escudería v5 ordenó la población con UNA sola
evaluación: `evaluar_poblacion_heats` con `SeedSequence([42, 999])`,
heats de 20, colisiones y 6000 pasos (~100 s), tomando el top 100 por
aptitud. Con esa sonda el idx 0 de v5 quedó primero con 3173.83 puntos,
y en el heat oficial corto de Mónaco (semilla 42) quedó descalificado
en la vuelta 9 con 14 choques, en 7.ª posición, mientras el idx 3 ganó
(10 vueltas, 437.25 s, 3 choques) pese a ser 4.º en la sonda corta
(3043.30). Los cinco finalistas oficiales fueron [3, 13, 17, 4, 16].

La descomposición de la aptitud del idx 0 en la sonda corta explica el
fallo. La aptitud es `s_total + 500·vueltas + 25·adelantamientos −
50·n_choques`, con los coeficientes en la fuente única
`HiperparametrosEngine` (`coef_a=1.0, coef_b=25.0, coef_c=0.0,
coef_d=50.0, bonus_vuelta=500.0`). El idx 0 sumó 1348.83 m de progreso,
2 vueltas, 43 adelantamientos y 5 choques:

`1348.83 + 500·2 + 25·43 − 50·5 = 1348.83 + 1000 + 1075 − 250 = 3173.83`

Los 43 adelantamientos valen 1075 puntos, el 33.9 % de su aptitud. Una vuelta de Mónaco mide 594.51 m y vale ~1095 puntos (594.51 de
progreso + 500 de bonus), así que 43 rebases en tráfico cerrado
equivalen a una vuelta entera. En un heat de 100 s (~2.3 vueltas al ritmo del ganador
oficial, 43.7 s/vuelta) no hay tiempo para que el progreso pese más
que una racha de rebases, ni para que aparezcan las paradas en pits
(2–3 por carrera oficial) o el daño acumulado. La sonda corta mide
quién farmea rebases en la salida, no quién termina carreras.

La sonda de un solo heat es además ruidosa por la partición. Medido en
Magi con la población reducida de 20 genomas v5 (sección 3), el idx 3
pasa de 3043.30 en la partición de 100 de la exportación a −32.64 en
la partición de 20: un toque contra el muro en los primeros metros
termina su episodio (en el motor, `chocado` termina la carrera) y se
queda en 0 vueltas. El idx 0 muestra la cara opuesta de la misma
moneda: en 3 repeticiones cortas sus heats son [2840, 157, 1282] con
vueltas [2, 0, 0] — una heat de suerte y dos choques iniciales. Una
sola partición no distingue al bueno del afortunado.

Hay un límite que esta sonda NO resuelve y la spec lo deja por escrito:
el motor y el juego oficial no miden lo mismo. En el motor, tocar el
muro termina el episodio; en El Autódromo el auto sigue y la
descalificación llega por reglamento. Por eso ningún finalista oficial
encabeza la sonda larga del motor (sección 3): el idx 3 queda 18.º de
20 con 0.33 vueltas medias. La sonda v6 arregla el ruido de selección
(un heat, corto), no la brecha motor/juego. Acercar ambas mediciones
es trabajo futuro y decisión de Francisco, no de esta spec.

## 2. Diseño de la sonda v6

La sonda corre cada genoma en 3 heats largos con particiones
distintas y ordena por vueltas medias antes que por aptitud media.

| Parámetro | Valor v6 | Justificación |
|---|---:|---|
| Heats por genoma (`n_heats`) | 3 | La etapa C del currículo ya promedia 3 evaluaciones; 1 heat deja pasar la suerte de partición (idx 0: [2840, 157, 1282]), 2 heats empatan con frecuencia, 3 rompen el empate y diluyen una heat de suerte a un tercio. |
| Pasos por heat (`max_pasos`) | 18000 (~300 s) | Al ritmo del ganador oficial (43.7 s/vuelta) son ~6.9 vueltas: varias vueltas completas, 2–3 paradas en pits y daño acumulado, como la etapa C. Con 6000 pasos solo hay ~2.3 vueltas y el rebase manda. |
| Autos por heat (`tam_heat`) | 20 | Igual que la etapa C y que la exportación v5: tráfico real de carrera. |
| Colisiones / pits | Sí / activos | Igual que el currículo: sin contactos no hay choques que penalizar ni tráfico que sortear. |
| Semillas | `SeedSequence([42, 999, r])`, r = 0, 1, 2 | 42 y 999 heredan la exportación v5; la tercera componente distingue las particiones y las deja fijas: repetir la sonda da el mismo resultado bit a bit. |
| Coeficientes | `Hiperparametros` (defecto: `ENGINE_DEFECTO`) | La sonda NO define coeficientes: lee `coef_a/b/c/d`, `bonus_vuelta`, `stall_pasos`, `stall_avance_min` y `n_oculta` de la configuración y los pasa al evaluador. Cambiar un coeficiente es cambiar `hiperparametros.py`, fuera de esta spec. Con un `Hiperparametros` completo, la sonda usa además `.pits` (estrategia del muro) y `.sesion` (pista y clave de clima, `tam_heat`, `max_pasos` cuando no es `None`) como valores por defecto del evaluador; los argumentos explícitos los sobrescriben. `.sesion.semilla` y `.sesion.generaciones` no se usan: las semillas de la sonda son fijas y la sonda no entrena. |

### Regla de ordenación (lexicográfica, en este orden)

1. **Más vueltas medias primero.** Cada vuelta vale ~1095 puntos de
   aptitud y un adelantamiento 25: ordenar solo por aptitud deja que
   44 rebases tapen una vuelta entera de diferencia. Las vueltas son
   la señal de largo horizonte; la aptitud ya las incluye, pero el
   rebase no debe poder compensarlas.
2. **A igualdad de vueltas medias, mayor aptitud media.** Dentro del
   mismo número de vueltas manda el progreso + rebases − choques de
   siempre, promediado entre los 3 heats.
3. **A igualdad de ambas, menos choques medios.** El coste en puntos
   del choque ya está en la aptitud (`coef_d`); aquí solo desempata,
   sin redefinir ningún peso. Un piloto igual de rápido y con menos
   contactos es menos riesgo de descalificación (el idx 0 oficial:
   14 choques → DQ; el ganador: 3).
4. **Si todo empata, menor índice original.** El orden es total y
   determinista.

### Finalista de sonda

Un genoma es *finalista de sonda* si completó al menos una vuelta en
cada uno de los 3 heats (`vueltas_minimas >= 1`): nunca se quedó en
cero por choque contra el muro o estancamiento al arrancar. Es un
marcador que la sonda devuelve y la exportación guarda, NO una puerta
de entrada: un genoma con media de 6 vueltas y un heat en cero sigue
por delante de uno consistente con media de 5, porque la media ya
penaliza el cero con dos vueltas de diferencia. En la medición de la
sección 3 los tres primeros de la sonda larga son finalistas de sonda.

### Quién no completa vueltas

Un genoma con 0 vueltas medias cae al fondo por la regla 1 y solo se
ordena entre los de 0 vueltas por aptitud media (regla 2): típicamente
el que más avanzó antes de chocar. No se descarta de la población:
la sonda ordena, no elimina; la exportación toma el top 100 de ese
orden.

## 3. Medición en Magi (población reducida, 20 genomas v5)

Población: índices v5 [0, 3, 13, 17, 4, 16, 1, 2, 5, 6, 7, 8, 9, 10,
11, 12, 14, 15, 18, 19] (los 6 primeros son el farmeador idx 0 y los
5 finalistas oficiales; el resto, relleno). Semillas `[42, 999, r]`.
Tiempos de pared en Magi (i7-7700, tras calentar Numba): sonda corta
3×6000 = 39.8 s (13.3 s/heat); sonda larga 3×18000 = 126.0 s
(42.0 s/heat). El heat largo cuesta más que los 16.7 s de la Tabla 2
de la spec del currículo porque allí la mayoría de autos moría pronto;
con v5 muchos sobreviven 5–6 vueltas y el heat corre los 18000 pasos.

**Tabla 1. Sonda larga 3×18000 (orden v6).**

| Puesto | v5 | Apt. media | Vueltas med. | Mín. | Adel. med. | Choq. med. | Finalista |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 7265.89 | 5.67 | 5 | 50.0 | 8.0 | sí |
| 2 | 2 | 6926.58 | 5.33 | 5 | 45.3 | 9.0 | sí |
| 3 | 6 | 6418.90 | 5.33 | 5 | 34.7 | 14.3 | sí |
| 4 | 5 | 5119.81 | 3.67 | 0 | 47.7 | 7.3 | no |
| 9 | **0** | 2957.75 | 2.00 | 0 | 33.7 | 7.7 | no |
| 10 | 16 | 2763.21 | 2.00 | 0 | 23.3 | 7.0 | no |
| 11 | 4 | 2674.68 | 2.00 | 0 | 26.3 | 7.3 | no |
| 14 | 17 | 2343.35 | 1.67 | 0 | 31.7 | 11.0 | no |
| 17 | 13 | 988.40 | 0.67 | 0 | 20.3 | 7.7 | no |
| 18 | 3 | 740.98 | 0.33 | 0 | 25.7 | 11.0 | no |

El idx 0 cae del 1.º puesto de la exportación v5 al 9.º de 20: su
heat de suerte (7434, 6 vueltas) queda diluida por dos heats de 0
vueltas (157 y 1282). El que encabeza, v5[7], es finalista de sonda
con vueltas [5, 6, 6] y la mayor aptitud media. Los finalistas
oficiales no encabezan en el motor por la brecha descrita en la
sección 1; la sonda v6 no promete reproducir el heat oficial, promete
que el orden no lo decida una sola partición.

**Tabla 2. Misma población, sonda corta 3×6000 (orden v6, para comparar).**

| Puesto | v5 | Vueltas med. |
|---:|---:|---:|
| 1 | 7 | 1.67 |
| 2 | 2 | 1.67 |
| 3 | 6 | 1.33 |
| 9 | 0 | 0.67 |

El orden es casi el mismo arriba ([7, 2, 6, 5, ...]) pero comprimido:
el idx 0 queda 9.º también, con vueltas medias 0.67 y heats
[2840, 157, 1282]. La diferencia está en la resolución: en la sonda
corta los dos primeros empatan a 1.67 vueltas medias, el tercero queda
en 1.33, y decide la aptitud (que es justo lo que farmea el rebase);
en la larga se separan a 5.67/5.33/5.33 vueltas y el progreso manda.
La sonda corta de UN solo heat (la de v5) sí coronaba al idx 0; la de
3 heats, corta o larga, ya no.

**Coste estimado para la población completa (200 genomas).** Sonda
corta de exportación (1 heat de 6000): 10 heats × 13.3 s ≈ 133 s
(~2.2 min). Sonda v6 (3×18000): 30 heats × 42.0 s ≈ 1260 s (~21 min).
El coste es el precio de la selección: se paga una vez por
exportación, no por generación.

## 4. Exportación v6

`exportar_escuderia(checkpoint, salida, *, metodo="v5")`: el valor por
defecto `"v5"` reproduce la exportación actual bit a bit (misma
semilla, mismos 6000 pasos, mismo `argsort`). Con `metodo="v6"` se
sondea con los valores por defecto de la sección 2 y se ordena por la
regla v6; se guardan las primeras 100 filas con sus aptitudes medias
y, además, `vueltas_medias`, `adelantamientos_medios`,
`choques_medios`, `vueltas_minimas` y `es_finalista` por genoma
exportado en `genomas.npz`, y `"sonda": "v6"`, `n_heats`, `max_pasos`,
`tam_heat`, `semillas` y una nota sobre `mejor_aptitud` en
`escuderia.json`. Con `vueltas_minimas` y `es_finalista` guardados, un
`[6, 6, 0]` (4.00 vueltas medias, no finalista) se distingue de un
`[4, 4, 4]` (4.00 vueltas medias, finalista) sin reejecutar la sonda.
`mejor_aptitud` en v6 es la aptitud media del 1.º por vueltas medias
en 3 heats de 18000 pasos, no comparable con la de v5 (1 heat de 6000
pasos). La sonda guarda su avance parcial junto a la salida
(`<salida>.sonda-checkpoint.npz`, sección 5): si la exportación muere a
mitad de la sonda, repetir el comando retoma desde la repetición
siguiente. La CLI añade `--sonda v5|v6` (por defecto v5); con `--etapa`
el flag se rechaza con error, no se ignora en silencio:

```bash
python -m neuro_engine.entrenar_curriculo --exportar --sonda v6 \
  --salida runs/ReoxLab-v6 --resume runs/curriculo/checkpoint-gen-018
```

La exportación v6 NO se ha ejecutado: no existe ninguna escudería v6
y la v5 queda intacta. Usar la sonda v6 para la escudería real es
decisión de Francisco, cuando vuelva: la sonda ordena la población
del checkpoint final de C, no reentrena nada.

## 5. Implementación y pruebas

- `src/neuro_engine/sonda_seleccion.py`: `sondear_seleccion()` (valores
  por defecto v6, `hiperparametros` opcional), `orden_seleccion()` y
  `ResultadoSonda` (matrices por heat, medias, `vueltas_minimas`,
  `es_finalista`, `orden`, semillas).
- `src/neuro_engine/entrenamiento_heats.py`: `evaluar_poblacion_heats`
  acepta los arreglos de salida opcionales `adelantamientos` y
  `choques`, con el mismo patrón y validación que `vueltas`. Sin ese
  cambio no se puede descomponer la aptitud por auto; la API y los
  tests existentes no cambian.
- `tests/test_sonda_seleccion.py`: (a) determinismo bit a bit
  repitiendo la sonda; (b) promediado multi-heat con el evaluador
  controlado por monkeypatch (una heat de suerte no encabeza) y
  contra llamadas directas al evaluador; (c) caso idx 0 con la
  escudería v5 real en población reducida: el farmeador no encabeza
  la sonda larga y sí lo hace un finalista de sonda. El test (c)
  usa 10 genomas [0, 3, 13, 17, 4, 16, 7, 2, 6, 5] con 3 heats de
  12000 pasos en lugar de los 18000 por defecto, para quedar por
  debajo de ~2 min (122.7 s en proceso aislado, ~110 s con Numba ya
  caliente); medido, el orden es [13, 4, 2, 3, 7, 0, 16, 5, 17, 6]
  con el idx 13 primero (4.00 vueltas medias, finalista) y el idx 0
  sexto (2.67 vueltas medias, un heat en cero). Con 20 genomas y
  18000 pasos el veredicto es el mismo (Tabla 1: idx 0 9.º de 20),
  pero el que encabeza es v5[7], finalista de sonda y no oficial:
  el orden depende del tamaño de la partición, y eso mismo es lo
  que la sonda multi-heat viene a domar.
- La suite completa del motor queda en verde, incluido el test de
  exportación v5 existente.
- Cobertura añadida por la revisión independiente: la CLI (`--sonda v6`,
  `--sonda v5` y el defecto llegan a `exportar_escuderia`; `--sonda`
  con `--etapa` se rechaza), el paso de un `Hiperparametros` real a
  `sondear_seleccion` (coeficientes y ancho oculto llegan al evaluador),
  el 4.º criterio de desempate (índice original), la validación de
  entradas de `orden_seleccion` y de semillas, y una exportación v6
  extremo a extremo con la sonda real (heats de 600 pasos por tiempo de
  suite; la sonda con los 18000 pasos por defecto se ejercita sin mock
  sobre 10 genomas, 142.5 s medidos en proceso aislado con Numba frío).

### Progreso, checkpoint y reanudación (m2)

La sonda completa tarda ~21 min con la población entera, así que
`sondear_seleccion` imprime una línea por repetición y por heat con su
tiempo (una línea por heat, cada ~42 s, y una por repetición al
completarla), y si se pasa `checkpoint=<ruta.npz>` guarda sus matrices
parciales tras cada repetición completada (escritura atómica: temporal
en modo 0644 + `os.replace`). Si el proceso muere, repetir la llamada
con el mismo checkpoint retoma desde la repetición siguiente: cada
repetición usa su propia `SeedSequence([42, 999, r])` y no depende de las
anteriores, así que reanudar da los mismos números bit a bit que correr
de una vez. Un checkpoint solo vale para la misma población (huella
sha256), los mismos `n_heats`, `max_pasos`, `tam_heat` y semillas, y los
mismos ajustes del evaluador (huella de motor, pits, pista y clima); si
no coincide o está corrupto, se ignora con un aviso y la sonda empieza
de cero. `exportar_escuderia` con `metodo="v6"` guarda el checkpoint
junto a la salida (`<salida>.sonda-checkpoint.npz`).

### Pits y sesión por defecto (m5)

Con un `Hiperparametros` completo, la sonda usa `.pits` y `.sesion`
como valores por defecto del evaluador (sección 2); los argumentos
explícitos de `sondear_seleccion` (`max_pasos`, `tam_heat`,
`ajustes_heat`) los sobrescriben. Con un `HiperparametrosEngine` o
`None`, solo el motor aporta valores. Pasar un `Hiperparametros` con
todo por defecto da los mismos números bit a bit que no pasarlo.

## 6. Pendiente (fuera de esta spec)

- Acercar la medición del motor a la del juego oficial (el muro que
  termina el episodio frente a la descalificación por reglamento):
  sin eso, la sonda v6 ordena bien dentro del motor pero no predice
  el orden del heat oficial.
- Decidir si la escudería v6 se exporta con la sonda v6 (Francisco).
- Los tiempos 437–473 s del heat oficial y demás decisiones v6 siguen
  pendientes de su vuelta; nada de esto los prejuzga.
