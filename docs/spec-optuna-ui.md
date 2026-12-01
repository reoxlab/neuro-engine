# Spec: Optuna + UI — hiperparámetros compartidos engine + pits

> Órdenes de Francisco: Optuna elegido 2026-11-30 21:50; refinamiento 21:55
> (fuente única, UI Entrenar, preset «mejores de Optuna»); refinamiento 21:56
> (engine Y pits; constantes físicas del reglamento aparte, no se tocan sin
> avisar); refinamiento 21:58 (por jugador y por escudería; tope de
> parámetros/neuronas por escudería; propuesta de número concreto — Francisco
> decide el número final).
> Prioridad si choca con la ventana de 5 h: diseño + config compartida + UI
> primero; trials pesados después.

## 0. Hechos medidos (sonda 2026-11-30 ~21:56, Magi i7-7700, 8 núcleos)

- `precalentar` con caché caliente: 0.3 s.
- 1 evaluación de heats etapa A (pob 200, heat 5, 9000 pasos, escalar): **157.3 s**,
  max=4428.6, media=1603.9. Una generación de etapa A (2 evals) ≈ 5.2 min.
- Carrera heat 20, 6000 pasos: escalar 10.3 s (max 3131.5), flota 10.1 s
  (max 3295.0). **La flota NO es equivalente en Carrera: diferencia máxima
  absoluta de aptitud 3110.79** (la flota omite carril/servicio de boxes con
  pits activos). Conclusión: **los heats van siempre por el camino escalar**.
- Entrenamiento escalar 45 gens, pob 200, 1500 pasos: 99 s en Magi (~2.2 s/gen).
- Currículo A/B/C completo por trial y semilla: ≈ 2 h en Magi, ≈ 1 h en HAL
  (etapa A en HAL: 6 gens en ~18 min, 21:31→21:49). El currículo oficial corre
  AHORA en HAL (etapa B desde 21:49); los trials NO van a HAL mientras esté
  ocupado: van a Magi (en reposo, carga 0.00) en paralelo (1 proceso por
  núcleo, 4 trabajadores).
- Baseline v4 (oficial): mejor aptitud **3466.43** (Mónaco, semilla 42, 120 kg,
  pits y daño ON, 4 finalistas). `escuderias/ReoxLab/escuderia.json`.
- `/status` NO se puede leer con `codex exec` (trata `/status` como prompt;
  sonda 21:52: 13,363 tokens gastados sin lectura). No repetir la sonda.

## 1. Fuente única: `neuro_engine/hiperparametros.py` (nuevo, en el motor)

Un solo módulo que leen `entrenar.py`, `evolucion.py`, `Coches`/`Carrera`,
el estudio Optuna y la UI de El Autódromo (vía `motor.asegurar_motor_en_path`).
Nada de dos listas distintas de parámetros.

```python
# Esquema (nombres exactos a implementar):
@dataclass HiperparametrosEngine   # evolución + red + fitness
@dataclass HiperparametrosPits     # estrategia del muro v1 (reglas)
@dataclass HiperparametrosSesion   # sesión: pista, población, generaciones...
@dataclass Hiperparametros         # agregado: engine + pits + sesion
    def a_config_evolucion(self) -> ConfigEvolucion
    def a_kwargs_coches(self) -> dict   # n_oculta, stall_*, bonus, pits...
    def a_dict(self) -> dict            # JSON (UI, presets, escuderias)
    @classmethod desde_dict(cls, d) -> Hiperparametros  # valida rangos
```

### 1.1 Engine (ajustable; UI + Optuna)

| Parámetro | Defecto | Rango UI | Rango Optuna | Notas |
|---|---|---|---|---|
| tam_poblacion | 200 | 8–200 | 50–200 (int) | UI ya existe |
| generaciones | 27 | 1–200 | — (fijo por fase) | UI ya existe |
| semilla | 42 | 0–999999 | {42, 7} (mediana; 123 confirmación) | UI ya existe |
| p_mut | 0.35 | 0.05–1.0 | 0.10–0.60 | prob. mutación por gen |
| sigma_ini | 0.25 | 0.05–1.0 | 0.10–0.50 | |
| sigma_fin | 0.05 | 0.01–0.50 | 0.01–0.15, ≤ sigma_ini | validar sigma_ini ≥ sigma_fin |
| decaimiento | lineal | {lineal, exponencial} | categórico | |
| torneo_k | 4 | 1–20 | 2–8 (int) | presión de selección |
| n_elites | 4 | 0–20 | 0–8 (int) | < tam_poblacion |
| n_exploradores | 2 | 0–20 | 0–6 (int) | |
| sigma_explorador | 0.5 | 0.05–2.0 | 0.20–1.00 | |
| escala_ini | 0.7 | 0.1–2.0 | 0.30–1.00 | desv. población inicial |
| n_oculta | 6 | {4, 5, 6} | categórico {4, 5, 6} | red 13→h→2; h=7 → 112 > tope |
| coef_a (progreso) | 1.0 | 0.5–2.0 | FIJO 1.0 | redundancia de escala: a solo reescala b, c, d; Optuna lo fija |
| coef_b (adelant.) | 25.0 | 0–100 | 0–50 | F = a·s_total + b·adelant. + c·victoria − d·choques |
| coef_c (victoria) | 0.0 | 0–1000 | 0–500 | NUEVO: bonus al ganador del heat (max s_total, desempate menor índice); hoy 0 |
| coef_d (choques) | 50.0 | 0–200 | 0–150 | hoy PENALIZACION_CHOQUE = 50 |
| bonus_vuelta | 500.0 | 0–2000 | 0–1000 | |
| tam_heat | 20 | 1–20 | 5–20 (int) | heats/currículo; el entreno escalar en vivo de la UI no lo usa (se guarda igual) |
| max_pasos | auto/6000 | 60–20000 | 3000–12000 (heats) | UI ya existe (auto por pista); límites de etapa A/B/C (9000/12000/18000) fijos por spec-curriculo |
| stall_pasos | 180 | 60–600 | 60–600 | pasos sin avance para declarar estancado |
| stall_avance_min | 1.0 | 0.5–3.0 | 0.5–3.0 | avance mínimo (m) que reinicia el contador |

### 1.2 Pits — estrategia del muro v1 (ajustable; UI + Optuna)

Se decide entrar a pits si el combustible disponible es menor que el consumo
estimado por vuelta más el margen, si el desgaste restante baja de 0.6 o si
el daño llega a 0.7. Por defecto se llena el tanque, se repara el daño y se
cambian las ruedas según el plan de stints.

| Parámetro | Defecto | Rango UI | Rango Optuna | Notas |
|---|---|---|---|---|
| pit_umbral_desgaste | 0.6 | 0.1–0.95 | 0.30–0.90 | W < umbral → parar por llantas |
| pit_consumo_vuelta | 25.0 | 5–60 | 15–35 (kg) | consumo estimado/vuelta (umbral de F) |
| pit_margen_combustible | 5.0 | 0–30 | 0–15 (kg) | margen extra sobre 1 vuelta |
| d_umbral_parada | 0.7 | 0.3–0.95 | 0.50–0.90 | D ≥ umbral → parada obligada |
| pit_ventana_decision | 80.0 | 10–200 | 20–150 (m) | metros antes de la entrada donde se decide |
| gas_objetivo_frac | 1.0 | 0.5–1.0 | 0.50–1.00 | Fracción objetivo de la capacidad del depósito. Se llena con 1.0. |
| cambio_ruedas | True | {sí, no} | categórico | Se omiten las llantas cuando es False. Se ahorra tiempo si limitaban el servicio. |
| reparar_en_parada | True | {sí, no} | categórico | Se conserva el daño cuando es False. Se ahorra tiempo si la reparación limitaba el servicio. |
| pit_caudal | 40.0 | 10–80 | 20–60 | caudal de combustible (kg/s) |
| pit_tiempo_llantas | 2.0 | 0.5–5.0 | 1.5–3.0 | duración del cambio de llantas (s) |
| k_rep | 4.0 | 0–12 | 2–8 | segundos de reparación por unidad de daño |
| compuesto_inicial | medio | blando, medio, duro | — | Compuesto de salida |
| plan_compuestos | (medio,) | Secuencia de nombres de la tabla | — | Un compuesto por parada |

Se ejecutan la reparación, el repostaje y el cambio de llantas en paralelo.
Se mide la duración del servicio como el máximo de los tres tiempos,
redondeado hacia arriba a pasos de simulación de 1/60 s. Se asigna
`parada_fase = "servicio"` hasta que terminen las tres tareas. Con los
valores por defecto, cargar 120 kg toma 3 s y reparar un daño de 1.0 toma
4 s. El servicio más largo con esos valores dura 4 s.

Se fija «mucho tiempo en pits» en más de **5 s por parada** de servicio.
Se obtiene al sumar 1 s al p95 medido de 3.2883 s y redondear hacia arriba
al segundo entero. En el corto oficial de Mónaco de 10 vueltas, con ReoxLab
v5, semilla 42, 120 kg, pits y daño activos, se midieron 34 paradas con el
modelo en paralelo. La media fue 2.5686 s, el máximo 3.5000 s y el máximo
sin reparación 2.3667 s. Se reprodujeron los resultados al repetir el heat
con `scripts/medir_paradas.py`.

Francisco Peña Gallardo aprobó los siguientes valores fijos el 2026-12-01.
Se usa `COMPUESTOS` de `hiperparametros.py` para validar nombres y obtener
el agarre normalizado y el multiplicador de desgaste.

| Compuesto | Agarre (μ) | Multiplicador de desgaste |
|---|---:|---:|
| blando | 1.10 | 1.8 |
| medio | 1.00 | 1.0 |
| duro | 0.92 | 0.6 |

Entrenar debe exponer `compuesto_inicial` y la secuencia ordenada
`plan_compuestos`. El muro selecciona el elemento en el índice igual al
número de paradas completadas. La primera parada usa el índice cero y, si
se agota la secuencia, se repite el último elemento. Con el plan vacío se
conserva el compuesto montado. Se aplica la selección al finalizar el
cambio de llantas y se restablece el desgaste a 1.0. Si se deshabilita el
cambio de llantas, se conserva el compuesto y el desgaste acumulado.

En Entrenar, el compuesto inicial es el campo `compuesto` de sesión (una sola fuente: `compuesto_inicial` del motor se mapea a él) y el plan es un campo de texto "blando,medio,duro" que se parsea al guardar.

### 1.3 Reglamento — constantes físicas (NO ajustables; NO en UI; NO en Optuna)

Marcadas en el módulo con `es_reglamento=True` y documentadas como tales.
No se tocan sin avisar a Francisco. Lista cerrada de 34 constantes:

- Carril: `pit_v_max` (60 km/h), `pit_long_entrada/salida` (50 m),
  `pit_semiancho` (3.0 m), `pit_separacion` (1.0 m).
- Daño/retiro: `d_umbral_retiro` (1.0, DNF), `k_dano`, `k_fuga`,
  `DANO_DEGRADA_FRENO/GIRO/VMAX`.
- Física del auto: `DT`, `LARGO/ANCHO_AUTO`, `v_max`, `v_min`, `omega_max`,
  `a_lat_max`, `tau_acel`, `tau_freno`, `M_BASE`, `C0/C1/C2`, `k_rodadura`,
  `k_desgaste`, `F_max` (capacidad 120 kg).
- Reglas de carrera: `AUTOS_POR_HEAT` (20), `CLASIFICACION_MIN_VUELTAS` (1),
  `VUELTAS_CORTO` (10), `GRACIA_TRAS_PRIMERO_PASOS` (3600), semillas oficiales.

### 1.4 Tope de parámetros por escudería — PROPUESTA (Francisco decide el número)

- **Propuesta: tope combinado = 98 parámetros entrenables por escudería**,
  sin cambio numérico: el tope combinado ya es 98 (config.py:
  `TOPE_PARAMETROS_COMBINADO = 98`); ahora cubre explícitamente
  **engine + muro** y se mide en parámetros, no en MB.
- Contabilidad: `parametros_engine(h) = (13+1)·h + (h+1)·2` → h=4: 66,
  h=5: 82, h=6: 98. `presupuesto_pits(h) = 98 − parametros_engine(h)` →
  h=6: 0, h=5: 16, h=4: 32.
- **El reparto de neuronas entre manejo y pits es la decisión estratégica
  central**: con h=6 todo el presupuesto es manejo y el muro es reglas (0);
  bajar a h=5 libera 16 parámetros para el estratega de pits (muro v3);
  h=4 libera 32. El muro v1 por reglas aporta 0 parámetros siempre.
- Regla de conteo para el estratega futuro (muro v3, árboles de decisión):
  1 parámetro por nodo de decisión (feature + umbral) y 1 por hoja (acción).
  Si el estratega fuese una red, sus pesos/sesgos cuentan igual que en el motor.
- Los **hiperparámetros NO cuentan** en el tope: son configuración (umbrales,
  tasas), no parámetros entrenables. El tope cuenta pesos/nodos.
- Validación: `validar_tope(n_oculta, parametros_pits)` levanta `ValueError`
  si `engine + pits > 98`. La UI valida al guardar (no deja pasarse) y
  Optuna busca solo dentro del tope (h ∈ {4,5,6} con presupuesto derivado).
- Si Francisco sube el tope, cambia UNA constante (`TOPE_PARAMETROS_COMBINADO`)
  en la fuente única y todo (motor, UI, Optuna) lo hereda.

## 2. Cambios en el motor (neuro-engine, rama dev)

1. Nuevo `src/neuro_engine/hiperparametros.py` según §1 (todo comentado en
   español; cada función con docstring: qué hace, parámetros, qué devuelve).
2. `Coches.__init__`: nuevos kwargs `n_oculta=6`, `gas_objetivo_frac=1.0`,
   `cambio_ruedas=True`, `reparar_en_parada=True` (+ los de pits que ya
   existen: se mantienen sus nombres). `self.capas = [n_entradas, n_oculta, 2]`.
   `decidir_muro`: `gas_objetivo_kg = F_max · gas_objetivo_frac`;
   `cambio_ruedas` y `reparar_en_parada` condicionan las tareas activas
   de `iniciar_parada`. Se ejecutan en paralelo con los valores de §1.2.
3. `Carrera.__init__`: kwargs passthrough `n_oculta`, pit-estrategia y
   `coef_*` (se pasan a cada `Coches`; los coef. se usan en la aptitud del heat).
4. `evaluar_poblacion_heats`: nuevos kwargs `pista=None` (defecto Mónaco),
   `clave_clima="monaco"`, `coef_a=1.0, coef_b=25.0, coef_c=0.0, coef_d=50.0`,
   `bonus_vuelta=500.0`, `n_oculta=6`, `pits: dict | None`. Aptitud del heat:
   `a·s_total + bonus_vuelta·vueltas + b·adelantamientos + c·(1 si ganador
   del heat) − d·n_choques`. `c` solo la cobra el ganador del heat.
5. `entrenar.py` CLI: flags `--n-oculta`, `--coef-b/c/d`, `--bonus-vuelta`,
   `--tam-heat` (heats), `--stall-pasos`, `--stall-avance`, `--pit-*` (los 11
   de §1.2), `--gas-objetivo-frac`, `--sin-cambio-ruedas`,
   `--sin-reparar`. Valores por defecto = comportamiento actual.
6. `ConfigEvolucion`: sin cambios (la red no es evolución); `entrenar()`
   acepta `n_oculta` y `pits` y los pasa al ambiente.
7. Tests nuevos: rangos/límites (cada validador rechaza fuera de rango),
   tope 98 (h=6 + pits>0 rechaza; h=5 + 16 acepta; h=5 + 17 rechaza),
   determinismo (misma semilla → misma aptitud bit a bit, 2 gens),
   `coef_c` solo lo cobra el ganador, `gas_objetivo_frac=0.5` carga la mitad,
   `cambio_ruedas=False` no resetea W. Suite completa en verde.

## 3. Cambios en el juego (autodromo, rama dev)

1. `config.py`: `ConfigEntrenamiento` gana los campos de §1.1–§1.2 (con los
   rangos de la fuente única; importa los validadores de
   `neuro_engine.hiperparametros`, no duplica rangos) + `preset` (ver §3.3).
   `__post_init__` valida rangos Y tope; error → `_mensaje_error` (ya existe).
2. `entrenamiento.py`: `Entrenador` construye `ConfigEvolucion` con los
   hiperparámetros engine y `Coches` con `n_oculta` + estrategia de pits
   (vía `Hiperparametros.a_config_evolucion()` / `a_kwargs_coches()`).
3. `Escuderia` (`escuderia.py`): `escuderia.json` guarda `hiperparametros`
   (dict completo); al cargar una escudería se restaura su ajuste en el
   editor y `continuar_entrenamiento` lo usa. Cada escudería guarda su
   propio ajuste.
4. Jugador: `presets/jugador.json` (en el repo del juego) guarda los últimos
   valores usados al pulsar Enter en Entrenar; el editor abre con esos
   valores (los ajustes del jugador). Si no existe, valores por defecto.
5. Preset «mejores de Optuna»: el estudio escribe
   `estudios/optuna/mejores-optuna.json` en neuro-engine (dict de
   hiperparámetros + nº de trial + objetivo + validación). El juego lo lee
   por la ruta del motor (`motor.asegurar_motor_en_path`); si no existe, la
   opción aparece deshabilitada con el texto «(aún sin estudio Optuna)».
6. Editor Entrenar (`juego.py` + `navegacion.py` + `ui.py`):
   - Campo `preset` PRIMERO: opciones {Por defecto, Mis ajustes, Mejores de
     Optuna}; al cambiarlo, carga esos valores en el resto de campos.
   - Después los campos actuales (nombre, pista, población, generaciones,
     semilla, combustible, max_pasos) y los nuevos: p_mut, sigma_ini,
     sigma_fin, decaimiento, torneo, élites, exploradores, sigma_explorador,
     escala_ini, capa oculta, coef. b/c/d, bonus vuelta, tamaño heat,
     stall pasos/avance, y los 11 de pits. Total ~30 campos.
   - **Una sola pantalla Entrenar con scroll**: `dibujar_editor` hace scroll
     vertical como `dibujar_lista` (↑↓ mueve el cursor y desplaza la vista);
     los campos fuera de pantalla no se dibujan. Teclado y ratón como hoy.
   - `CampoEditor`: soporta flotantes (paso decimal; texto con ≤3 decimales
     sin ceros inútiles), booleanos (opciones Sí/No) y categóricos.
   - Al pulsar Enter: valida (rangos + tope 98); si falla, mensaje de error
     y no empieza; si pasa, guarda `presets/jugador.json` y entrena.
   - Ayuda (`dibujar_ayuda`): una línea que diga que los hiperparámetros
     de evolución y pits se ajustan en Entrenar y que Optuna puede proponer
     los mejores (preset).
7. Tests nuevos (headless, SDL dummy): config rechaza fuera de rango y
   tope excedido; editor con ~30 campos navega con scroll (cursor llega al
   último campo); preset «Mejores de Optuna» carga valores de un JSON
   temporal; escudería guarda y restaura hiperparámetros; jugador.json
   round-trip. Suite completa en verde.

## 4. Estudio Optuna (`src/neuro_engine/estudio_optuna.py`, nuevo)

- Espacio = **los mismos rangos de §1** (importados de `hiperparametros.py`,
  no copiados): si la UI cambia un rango, el estudio lo hereda.
- Sampler `TPESampler(seed=42)`; almacenamiento SQLite
  `estudios/optuna/estudio.db`; cada trial guarda hiperparámetros, objetivo,
  semillas, duración y validación en `estudios/optuna/trials/`.
- **Fase 1 — screening escalar (barato)**: objetivo = mediana sobre semillas
  {42, 7} de `mejor_aptitud_monaco + 250·(progreso_spa + progreso_suzuka)/2`
  tras 27 gens escalares con flota (Mónaco, 1500 pasos; progreso = telemetría
  del mejor genoma reevaluado en Spa/Suzuka, 1500 pasos). Parámetros: los de
  evolución + `n_oculta` + `stall_*`. 24 trials. Coste ≈ 2–4 min/trial
  (paralelo ×4 en Magi).
- **Fase 2 — heats (caro)**: objetivo = mediana sobre semillas {42, 7} de la
  mejor aptitud tras currículo solo-etapa-A (6 gens, heats 5, 9000 pasos,
  2 evals, siembra v4). Parámetros: `coef_b/c/d`, `bonus_vuelta`, `tam_heat`,
  `max_pasos`, estrategia de pits (§1.2); el resto fijo en lo mejor de Fase 1.
  12 trials. Coste ≈ 1 h/trial (2 semillas) en Magi; paralelo ×4.
- **Confirmación**: top-3 de Fase 2 → currículo A/B/C completo (semilla 42) +
  validación en heat oficial (20 autos, 6000 pasos, semilla 42) en
  Mónaco/Spa/Silverstone: finalistas (≥1 vuelta) + aptitud media + mejor.
  Comparar contra baseline v4 (3466.43, 4 finalistas, Mónaco).
- **Decisiones que NO toma Optuna**: los coeficientes a/b/c/d DEFINITIVOS los
  fija Francisco; Optuna propone. El número final del tope (98 propuesto)
  lo decide Francisco.
- Al terminar, escribe `estudios/optuna/mejores-optuna.json` (preset de la UI)
  + `estudios/optuna/informe.md` (tabla de trials, mejor configuración,
  comparación con baseline, validación multi-pista).
- CLI: `PYTHONPATH=src python -m neuro_engine.estudio_optuna --fase 1|2
  --trials N --trabajadores 4 --semillas 42,7 --salida estudios/optuna`.

## 5. Criterios de aceptación

- [ ] `pytest`/`unittest` en verde en ambos repos (motor y juego).
- [ ] Se repite el corto oficial v5 con resultados idénticos. El servicio
      tiene media ≤4 s, p95 ≤5 s y máximo sin reparación ≤5 s. Reparar el
      daño máximo y llenar un depósito vacío toma al menos 1 s más que
      cambiar solo las llantas. El objetivo de combustible modifica la
      duración cuando domina el repostaje.
- [ ] La UI Entrenar expone los ~30 campos con scroll, valida rangos y tope,
      guarda por escudería y por jugador, y carga el preset de Optuna.
- [ ] Identidad (§7): nombre, librea (escudo procedural) y siglas en
      Entrenar con vista previa del escudo; guardado en escuderia.json.
- [ ] Grand Prix (§8): opción de menú que corre con TODAS las escuderías
      guardadas, con tabla y JSON `gran-premio-*`.
- [ ] Commits frecuentes a Gitea dev (§9): pull antes de push, sin
      reescribir historia.
- [ ] Extras (§10): vista previa de librea en Entrenar; tabla de puntos
      del campeonato con sistema propuesto F1 marcado como decisión
      pendiente; comparar 2 escuderías; duplicar (copia completa con
      genomas); barra de neuronas con reparto manejo/pits; velocímetro
      escalado ×3.89 con regla de pits y nota visible (§10.6); overlays
      TV: torre de posiciones, gaps y tiempos por vuelta (§10.7).
- [ ] El estudio corre 1 trial piloto de cada fase (1 semilla, escala mínima)
      y escribe `mejores-optuna.json` válido que la UI carga.
- [ ] Toda función nueva comentada en español (regla de Francisco).
- [ ] Graphify actualizado en ambos repos; commit por paquete en `dev`,
      nunca `main`; nota Obsidian + espejo Nextcloud.
- [ ] Revisión independiente del paquete (OpenCode gratis o Hydrogen/Flash
      de reox.labs; NO Argon/Neon/Carbon/Opus 5.5, agotados).

## 7. Identidad de la escudería (orden de Francisco 2026-11-30 22:05)

Apartado en la pantalla Entrenar: NOMBRE, LOGO y COLORES del auto.
Versión más simple que funciona y queda bien: **logo = escudo procedural
que ya existe** (`vista.dibujar_escudo`, pentágono con las siglas); NO
subida de imagen en v1 (futuro).

- Campos nuevos en el editor Entrenar (sección «Identidad», antes de los
  hiperparámetros): `nombre` (ya existe, texto), `librea` (opciones:
  «ReoxLab» + los 11 equipos de `assets/libreas.json` — solo colores y
  siglas, sin logotipos reales), `siglas` (texto, 3 letras, defecto: 3
  primeras del nombre en mayúsculas). La librea fija los 4 colores del
  auto (carroceria, alerones, acentos, numero) y del escudo.
- Vista previa: el escudo procedural se dibuja en vivo en la esquina
  superior derecha de la pantalla Entrenar, con los valores actuales de
  los campos (librea + siglas).
- Guardado: `Escuderia` gana `librea: str = "ReoxLab"`,
  `siglas: str = ""` (vacío = derivar del nombre) y `colores: dict`
  (carroceria/alerones/acentos/numero en hex, resueltos de la plantilla al
  guardar, para que el escudo se dibuje aunque cambien las plantillas).
  `escuderia.json` los incluye; `cargar` restaura; archivos viejos sin
  ellos usan librea ReoxLab + siglas del nombre. La estructura en disco no
  cambia: `escuderias/<Nombre>/escuderia.json + genomas.npz`.
- Cableado: la librea guardada alimenta el lookup de libreas que ya usa
  `vista` (escudos en clasificación/resultados y sprite del auto en
  carrera en vivo); fallback ReoxLab si falta.
- Tests: round-trip guardar/cargar con identidad; archivos viejos cargan
  con defecto ReoxLab; el escudo se dibuja sin error con cada plantilla.

## 8. Apartado Grand Prix (orden de Francisco 2026-11-30 22:05)

Nueva opción del menú principal: «Gran Premio». Carga TODAS las
escuderías guardadas y corre la carrera con ellas. Reutiliza
`competicion.py` (no duplicar la lógica): `clasificar`,
`dividir_en_heats`, `correr_heat`, `tabla_campeonato` y las reglas
oficiales (heats ≤20, clasificación mínima 1 vuelta, formato corto/real,
semillas fijas 42, tabla y JSON de resultados).

- Menú: añadir «Gran Premio» a `OPCIONES_MENU`/`ACCION_MENU` y
  «gran_premio» a `PANTALLAS` (`navegacion.py`).
- Pantalla: editor como el de Competición (pista, formato, semilla,
  combustible, velocidad en vivo) pero SIN selección de escuderías:
  al pulsar Enter corre con todas las guardadas (cada una inscribe sus
  20 mejores, igual que Competición). Si no hay escuderías, mensaje de
  error como el actual.
- Ejecución: refactorizar `_correr_competicion(cfg, escuderias=None)` en
  `juego.py` de forma que `None` = todas las guardadas; el Gran Premio
  llama al mismo pipeline (clasificación, heats en vivo con avance,
  tabla, pantalla de resultados). El JSON de resultados se guarda en
  `resultados/gran-premio-<pista>-<sello>.json` con `"tipo": "gran-premio"`.
- Tests (headless): con 2 escuderías de juguete (genomas aleatorios
  deterministas, 1 con aptitud para clasificar) el Gran Premio carga
  todas sin selección, divide en heats y escribe el JSON con tipo
  gran-premio; sin escuderías devuelve error sin correr.

## 9. Régimen de commits durante la ausencia de Francisco (22:05)

Francisco entra a cirugía el 2026-12-01 y estará fuera unos días.
Durante su ausencia: **commits frecuentes a Gitea dev** para no perder
ningún avance; valen checkpoints de trabajo en curso además de los
paquetes verificados. Reglas: `git pull --ff-only origin dev` antes de
cada push; si no es fast-forward, `git pull origin dev` (merge) y luego
push; NUNCA `git push --force`, NUNCA reescribir historia publicada.
Cada commit con mensaje claro (qué cambia + estado: «checkpoint» o
«verificado»).

## 10. Extras de interfaz aprobados (Francisco 2026-11-30 22:07)

### 10.1 Vista previa de la librea (en Entrenar, antes de guardar)

Además del escudo (§7): ver el AUTO con los colores y el logo elegidos
antes de guardar. Reutilizar el prerender del sprite procedural de
`vista.py` (el mismo que usa la carrera en vivo) para la librea elegida:
en la pantalla Entrenar, junto al escudo, se dibuja el auto visto desde
arriba con carroceria/alerones/acentos/numero de la librea. Si el
prerender exigiera estado de carrera, alternativa aceptada: escudo grande
+ 4 muestras de color (carroceria, alerones, acentos, numero) con sus
códigos hex. La vista previa se actualiza en vivo al cambiar librea o
siglas.

### 10.2 Tabla de puntos del campeonato (24 carreras)

Puntos por escudería a lo largo de las 24 carreras (una por pista F1) y
clasificación general. **No hay sistema de puntos definido: se propone
uno y queda como DECISIÓN de Francisco, no definitivo.**

- **Sistema propuesto (estilo F1, pendiente de decisión)**: por carrera
  (Gran Premio en una pista), según `posicion_general` de
  `tabla_campeonato`: 1.º 25, 2.º 18, 3.º 15, 4.º 12, 5.º 10, 6.º 8,
  7.º 6, 8.º 4, 9.º 2, 10.º 1; 11.º o peor, Retirado, Descalificado y
  No clasificado: 0. Sin punto por vuelta rápida en v1 (el juego no la
  registra como tal; posible añadido). El JSON guarda
  `"sistema_puntos": "propuesto-f1-25-18-15 (pendiente de decisión de
  Francisco)"` para que no se confunda con definitivo.
- Acumulación: `resultados/campeonato.json` con puntos por escudería
  (total, victorias, podios), desglose por pista/carrera y el sistema
  usado. Cada Gran Premio suma sus puntos al campeonato (no duplica si se
  repite la misma pista: la última carrera en esa pista manda; anotado
  en el JSON).
- Pantalla «Campeonato» (opción del menú principal): tabla general
  (posición, escudería, puntos, victorias, podios) + desglose por
  carrera. Reutilizar `dibujar_lista` / `dibujar_resultados`.

### 10.3 Comparar dos escuderías lado a lado

Opción «Comparar» (en «Mis escuderías» o menú): elegir 2 escuderías
guardadas (reutilizar el patrón de selección de Competición) y mostrar
lado a lado: identidad (nombre, librea, siglas), hiperparámetros
(cada campo, ambos valores), resultados (n.º autos, mejor aptitud,
generaciones, puntos del campeonato si los hay, mejor tiempo en carrera
—buscado en `resultados/*.json`—, finalistas = nº de «Terminado» en
esos JSON). Solo lectura; sin entrenar desde ahí.

### 10.4 Duplicar escudería

En «Mis escuderías»: acción «Duplicar» sobre una guardada. Pide el nuevo
nombre (campo de texto, patrón existente) y crea
`escuderias/<Nuevo nombre>/` como **copia COMPLETA: genomas.npz +
escuderia.json con el nuevo nombre** (documentado aquí y en la UI: la
duplicada hereda población e hiperparámetros y sirve de base para seguir
entrenando). Si el nombre ya existe, error sin sobrescribir.

### 10.5 Barra de neuronas (mientras se ajusta)

En la pantalla Entrenar, bajo los campos: barra horizontal con
neuronas/parámetros usados contra el tope por escudería y el reparto
visible: `Neuronas: 98/98 · manejo 98 · pits 0 · libres 0` (ejemplo con
h=6). Se actualiza en vivo al cambiar la capa oculta. El tope mostrado
es el propuesto (98, decide Francisco); la barra se pone en rojo si el
ajuste excede el tope (la validación al guardar ya lo impide, §3).
En v1 el muro por reglas aporta 0; cuando llegue el estratega v3, su
presupuesto (98 − manejo) aparece en la misma barra.

### 10.6 Velocímetro escalado (decisión final de Francisco 22:15; corrige y ANULA la escala real de las 22:14)

La física NO se reescala (sin tocar v_max ni constantes, sin
reentrenamiento; gen-27 y v4 siguen válidos; el currículo sigue). Solo el
FRONTEND muestra la velocidad escalada. Intención (22:16): dar la
sensación de una carrera real, como una transmisión de F1.

- Factor: tope del sim 90 km/h (v_max 25 m/s) → 350 km/h mostrados:
  `FACTOR_ESCALA_VELOCIDAD = 350 / 90 ≈ 3.89`. En pista:
  `mostrada = v_sim_m_s · 3.6 · 3.89`.
- El HUD de la vista de carrera hoy NO muestra velocidad: se añade la
  línea `VELOCIDAD  {v:.0f} km/h` del líder (como en TV), con la misma
  tipografía del resto del HUD.
- Regla de pits (el límite del sim es 60 km/h; escalado daría 233 km/h,
  sin sentido): **en el carril de pits y en parada, la velocidad se
  muestra SIN escalar** (km/h del sim) y el límite mostrado es el real,
  60 km/h. El HUD lo indica con `· PITS (límite 60 km/h)`.
- Nota visible y permanente: en el pie de la vista de carrera y en el
  tutorial (`dibujar_ayuda`): «Velocidades mostradas escaladas a valores
  reales de F1 (×3.89); en boxes, velocidad real del pit lane
  (límite 60 km/h)».
- Función `velocidad_mostrada_kmh(v_m_s, en_pits=False)` en `vista.py`
  (o donde viva el HUD), con tests: 25 m/s en pista → 350 km/h; 0 → 0;
  16.67 m/s en pits → 60 km/h; factor = 350/90.
- Overlays estilo TV: ver §10.7 (aprobados 22:17, entran ahora).

### 10.7 Overlays estilo TV (aprobados por Francisco 22:17, «Dale a ello»)

Sensación de carrera real, como una transmisión de F1. El backend
calcula como necesite; el frontend muestra escalado donde toque (solo
el velocímetro, §10.6). **Los tiempos por vuelta se muestran TAL CUAL
se miden en el sim (segundos), SIN escalar** — son duraciones medidas,
no velocidades.

- **Torre de posiciones en vivo**: en la vista de carrera (panel lateral
  o superior, reutilizando el estilo del HUD), orden de carrera con cada
  auto: posición, escudería, compuesto (v1: «medio» para todos; la
  columna existe aunque hoy no varíe). Datos: `Carrera.ranking()` +
  nombres de escudería que conoce `juego.py` (participantes en orden de
  parrilla); la torre se redibuja en cada render en vivo.
- **Diferencias (gaps)**: por auto, gap con el de adelante y con el
  líder, en segundos, como en TV (`+1.234`, líder `Intervalo`).
  Definición: `gap = (s_delantero − s_propio) / max(v_propio, 2.0)`; si
  el auto está parado (v < 2 m/s) o es el líder, se muestra `—` (líder)
  o el gap con la última v válida. Helper `Carrera.gaps()` (motor, con
  tests) que devuelve por auto `(gap_adelante_s | None,
  gap_lider_s | None)`.
- **Tiempos por vuelta**: última vuelta, mejor vuelta (del líder o del
  auto enfocado) y mejor vuelta de la carrera con el auto que la hizo.
  Cronometraje en `Carrera` (motor): al detectar que un auto incrementa
  `vueltas`, registra el tiempo (`paso_num · DT`); `Carrera` guarda
  `tiempos_vuelta: list[list[float]]` por auto y expone
  `ultima_vuelta(i)`, `mejor_vuelta(i)` y `mejor_vuelta_carrera() ->
  (tiempo_s, indice_auto) | None`. La vista muestra: `ÚLTIMA`, `MEJOR`
  (del líder) y `MEJOR CARRERA {tiempo} ({escudería})`.
- Tests: gaps con 2 autos (separación conocida → gap esperado);
  tiempos de vuelta con una carrera corta simulada (2 vueltas
  completadas → última y mejor coinciden con los pasos · DT); la torre
  ordena por `s_total` descendente.
- No ampliar: más overlays (sectores, neumáticos por stint, clima en
  pantalla) quedan para después.

## 11. Fuera de alcance (no hacer)

- No tocar las constantes del §1.3 sin avisar a Francisco.
- No cambiar el número del tope (98 propuesto; decide Francisco).
- No correr el sweep completo de trials en este paquete (va después, en
  background en Magi, 4 trabajadores; el currículo sigue en HAL).
- No tocar `main`; no publicar nada; no inventar URLs ni datos.
