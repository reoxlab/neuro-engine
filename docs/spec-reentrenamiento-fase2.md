# Spec — Reentrenamiento con tráfico y daño (Fase 2, C1 opción i)

Decisión de Francisco 2026-11-30 18:50: reentrenar con tráfico y daño para que
el formato corto oficial (19 clasificados, Mónaco, semilla 42) tenga finalistas.
Coordinador: Rixuko. Implementación: Codex como rixuko en Magi. Entrenamiento: HAL.
Verificación final: Magi.

## Problema (verificado)

Heat oficial corto: 0 finalistas, máx. 3 vueltas, 6 retirados, 13 DQ, 7 paradas;
reproducido 3 veces bit a bit. El experimento daño-OFF demostró que la causa
dominante NO es el daño: es la semántica del motor (primer toque de muro = fin
de episodio) + genomas entrenados en solitario, sin tráfico ni daño, en
episodios de ~1 vuelta. En solitario SÍ hay finalistas (índice 15: 10 vueltas,
404.32 s, 3 paradas) y en heat de 2 (1 finalista).

## Estado base

- Motor dev `82902da` (pits v3 + daño en flota + exclusión de autos en parada
  en `_resolver_choques`); juego dev `92314e4` (94/94 tests; motor 329 passed).
- Observación v3: 11 entradas (7 rayos + v + W_long + W_lat + F/F_max),
  red 11→6→2 = 86 parámetros; tope combinado 86.
- Escudería ReoxLab: 100 genomas v3 (86), mejor aptitud 1641.5, 80 generaciones,
  Mónaco, 65 kg (el heat oficial corre a 120 kg).
- La flota (`flota.py`, `prange`) NO modela colisiones entre autos ni el carril
  de pits; `Carrera` sí resuelve choques OBB por pares (escalar o por lotes +
  resolver). Entrenar con tráfico exige el camino escalar de `Carrera`.

## Diseño decidido (coordinador)

### 1. Observación v4: 13 entradas (11 + 2 de tráfico)

Las dos entradas de tráfico son las decididas en el currículo del 2026-11-30
01:16: **distancia al de adelante y distancia al de atrás**.

- `obs[11] = clip(d_adelante / 60, 0, 1)`; `obs[12] = clip(d_atras / 60, 0, 1)`.
- `d_adelante` = menor `(s_otro - s_propio) mod L` sobre los otros autos en
  pista (L = longitud total); `d_atras` = menor `(s_propio - s_otro) mod L`.
  Si no hay otro auto en 60 m por ese lado, la entrada vale 1.0 (nadie).
- Red v4: **13→6→2 = 98 parámetros**. Tope combinado: 86 → **98**
  (actualizar `PARAMETROS_MOTOR` y `TOPE_PARAMETROS_COMBINADO` en
  `autodromo/src/autodromo/config.py` y la doc que cite el tope 86).
- `Coches` gana el flag `trafico_en_obs: bool = True` (por defecto) y el
  atributo `otros`: lista de tuplas `(s, v, activo)` de los demás autos,
  que `Carrera` actualiza cada paso antes de calcular observaciones.
  `activo` = no terminado y no en pits/parada (los autos en pits/parada no
  cuentan como tráfico: están fuera de la línea de carrera).
- En solitario (`otros` vacío) y en flota, las dos entradas valen 1.0
  (neutro exacto: la flota evalúa episodios en solitario, así que el neutro
  es el valor correcto, no una aproximación).
- `N_PARAMETROS_V4 = 98`; `expandir_genoma_a_v4` (v3 86 → v4, v2/v1 → v4)
  siguiendo el patrón de `expandir_genoma_a_v3`: pesos nuevos a cero, de
  modo que un genoma v3 expandido se comporta EXACTAMENTE igual en solitario
  (las entradas nuevas valen 1.0 constante y sus pesos son 0). Verificarlo
  con un test: episodio en solitario con genoma v3 vs su expansión v4 dan
  la misma trayectoria bit a bit.
- **M4 NO se implementa**: la decisión M4 (rayo central a 50 m,
  `r_max(θ)=15+35·cos²θ`) sigue sin decidirse. Las entradas de tráfico son
  distancias Δs a lo largo de la pista, NO un rayo; no hay interacción con
  M4 y no se toca `r_max` ni los ángulos de los rayos.

### 2. Regla de stall en fase 2 (sin eliminar por ir detrás de un lento)

En `Coches.paso`, §6 (detección de estancamiento): el contador
`_pasos_sin_avance` se CONGELA (no incrementa) si el auto de adelante más
cercano cumple a la vez: `d_adelante < 10 m`, está `activo` (no terminado,
no en pits/parada) y `v_adelante > 0.5 m/s`. Si el de adelante está parado
o retirado, el stall cuenta normal (hay que rodearlo; la entrada de tráfico
permite verlo). En pits/parada el stall ya se congela (comportamiento actual,
no tocar). El auto de adelante se obtiene del mismo cálculo de tráfico de
`observacion()` (cachear en `self` el snapshot usado en el último
`observacion()`; si `paso()` se llama sin `observacion()` previa, calcularlo
desde `self.otros`).

### 3. `Carrera`: modo fantasma, adelantamientos, tráfico

- Nuevo parámetro `colisiones: bool = True`. Con `False` (fase 1, fantasmas)
  se salta `_resolver_choques`: los autos se ven (entradas de tráfico) pero
  no se tocan ni suman daño por contacto.
- Cada paso, antes de calcular observaciones, actualizar `coche.otros` de
  cada auto desde los demás (`s` = `coche._s_ultimo`, `v` = `coche.v`,
  `activo` como arriba). En el camino por lotes (`paso_lote`) el tráfico
  también debe actualizarse (los `Coches` se sincronizan desde la flota;
  calcular `otros` tras la sincronización, antes de leer observaciones).
- Adelantamientos: `Carrera` lleva `adelantamientos: list[int]` (uno por
  auto). Cada paso, ordena los autos EN PISTA (no terminados, no en
  pits/parada) por `s_total`; cuando un auto mejora su puesto respecto al
  paso anterior, suma 1 adelantamiento. Exponer el conteo en la telemetría
  de la carrera (atributo público; si `correr_heat` del juego lo necesita,
  añadirlo a sus resultados como `adelantamientos`).
- No cambiar la parrilla, la gracia tras el primero, ni las reglas de
  choque (v *= 0.5 ambos, sin corrección posicional, anti-reconteo).

### 4. Flota: entradas de tráfico neutras

- Añadir el flag `TRAFICO_EN_OBS` al dict de parámetros de flota y escribir
  `obs_out[i, 11] = 1.0` y `obs_out[i, 12] = 1.0` cuando `trafico_en_obs`
  (mismo patrón que viento/combustible). `n_entradas` pasa a 13.
- Test de equivalencia lote↔escalar para obs v4 (como los existentes).

### 5. Fitness en heats (provisional)

`F = s_total + bonus_vuelta·vueltas + 25·adelantamientos − 50·n_choques`
(a=1, b=25 provisional, c=0 en entrenamiento — no hay concepto de victoria
en un heat de selección —, d=50 el existente `PENALIZACION_CHOQUE`).
Documentar en el código que a, b, c, d definitivos los fija Francisco.

### 6. Entrenamiento en heats (módulo nuevo)

- Nuevo `src/neuro_engine/entrenamiento_heats.py` + CLI
  (`python -m neuro_engine.entrenar_heats` o script equivalente; seguir el
  patrón de `entrenar.py`/`main()`).
- `evaluar_poblacion_heats(poblacion, ...)`: parte la población en heats de
  20 (partición determinista por semilla de generación), cada heat es una
  `Carrera` escalar en Mónaco, semilla 42, `clave_clima="monaco"`,
  `semilla_clima=42`, `pits_activo=True` (daño ON), F_max 120 kg,
  `max_pasos=6000` (~100 s, ~3 vueltas a ritmo de carrera: enseña el muro
  de la vuelta 2, que el entrenamiento a 1500 pasos nunca veía),
  `colisiones` según la fase. Fitness por individuo según §5.
- Reutilizar `ConfigEvolucion`, `siguiente_generacion`,
  `estadisticas_generacion`, `guardar_checkpoint` / `cargar_checkpoint` de
  `evolucion.py`. Los checkpoints guardan en `meta` la fase, `colisiones` y
  `max_pasos` (mismo formato que `entrenar.py` para poder reanudar).
- Siembra: cargar `autodromo/escuderias/ReoxLab/genomas.npz` (100×86),
  expandir a v4 (98). Población 200 = 100 semillas + 100 mutantes
  (semilla aleatoria + ruido gaussiano σ=0.05).
- Currículo: **Fase 1 (fantasmas)**: 5 generaciones, `colisiones=False`.
  **Fase 2**: 12 generaciones desde el checkpoint de fase 1,
  `colisiones=True`. (Si la medición de coste lo exige, ajustar el número
  de generaciones de fase 2 y AVISAR al coordinador antes de lanzar el
  entrenamiento largo; no lanzar 17 generaciones a ciegas.)
- **NO lanzar el entrenamiento largo en esta tarea.** Implementar, probar y
  MEDIR: tiempo de 1 heat de 20 × 6000 pasos escalar en Magi, y tiempo
  estimado de 1 generación (10 heats) y de fase 1 + fase 2. Reportar los
  números. El coordinador lanza el entrenamiento en HAL tras dimensionarlo.

### 7. Paquetes y commits (rama `dev`, NUNCA `main`)

1. Motor v4: `Coches` (obs v4, tráfico, stall), `Carrera` (fantasmas,
   adelantamientos, otros), `Flota` (neutro), `expandir_genoma_a_v4`,
   tests nuevos (expansión bit a bit en solitario, tráfico adelante/atrás,
   stall congelado detrás de un lento, stall normal detrás de un parado,
   fantasmas sin choques, adelantamientos, equivalencia flota v4).
2. Entrenamiento en heats: módulo + CLI + tests (1 generación pequeña en
   heats de 20 con población de juguete; determinismo: misma semilla →
   mismas aptitudes bit a bit).
3. Juego: tope 98 en `config.py`; verificar que clasificación + heat
   funcionan con v4 (la clasificación por flota usa el neutro de §4).
   NO tocar el test del heat oficial en este paquete: con la escudería
   vieja (v3, expandida a v4) el resultado esperado SIGUE siendo 0/19
   finalistas — es la guarda de regresión hasta que la escudería se
   refresque con la población reentrenada (eso lo hace el coordinador tras
   el entrenamiento, actualizando entonces el test a ≥1 finalista).
- Un commit por paquete terminado Y verificado (tests en verde). Nada a
  GitHub para el juego (solo Gitea privado); cambios del motor en dev de
  neuro-engine con sus propios commits. Push a `dev` (Gitea) al final de
  cada paquete verificado.

## Reglas

- TODA función nueva o modificada lleva docstring en español (qué hace,
  parámetros, qué devuelve, lo no obvio). Sin excepciones.
- Tests en verde antes de dar nada por hecho (`pytest` motor; `pytest`
  juego). No romper `test_heat_oficial_corto_reoxlab_19_clasificados`
  (0/19 con escudería vieja) ni `test_servicio_boxes_solitario_10_vueltas`.
- PROHIBIDO: Argon, Carbon, Neon, Opus/Sonnet 5.5, Codex de reox.
  Este trabajo lo haces TÚ (Codex como rixuko, cuenta Plus nueva).
- No toques M4, ni la parrilla, ni las reglas de choque, ni `main`.

## Entregable de esta tarea

Implementación + tests en verde + commits en dev + medición de coste de
1 heat (20×6000 escalar) y estimación por generación. Reporta: archivos
tocados, commits (hash), resultados de tests, tiempo medido del heat y
estimación fase 1 + fase 2, y cualquier desviación de esta spec.
