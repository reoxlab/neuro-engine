# Notas de diseño — neuro-engine

Motor compartido de neuroevolución para la serie de Reox Lab (coches,
cohetes, voladores, serpientes, naves). Python + Numba, sin gradientes:
población de redes pequeñas, elitismo + torneo + mutación gaussiana con
sigma decreciente, semilla fija.

## Decisiones principales

- **Un solo motor, cinco ambientes.** El núcleo (`red`, `rayos`,
  `evolucion`, `ambiente`) no sabe nada de coches ni de cohetes. Cada
  ambiente implementa la misma interfaz: `reset`, `observacion`, `paso`,
  `aptitud`, `terminado`, `telemetria`, más `n_entradas`, `capas` y
  `nombre`. El entrenador (`entrenar.py`) es genérico.
- **Genoma plano e inicialización unificada.** La red es un vector de
  flotantes (pesos + sesgos). Tanto `Red.genoma_aleatorio()` como
  `evolucion.inicializar_poblacion()` muestrean todos los genes (pesos y
  sesgos) de `N(0, 0.7)`. La clase `Red` aplica UNA activación por capa;
  las salidas con activaciones mixtas (dirección tanh + velocidad sigmoid
  en coches y cohetes) se resuelven en `accion_desde_salida` de cada
  ambiente, con la capa de salida en lineal. Las acciones discretas
  (serpientes, naves) se resuelven por argmax fuera del forward.
- **Sin cruce.** En redes densas pequeñas sin marcas históricas, cruzar
  pesos de dos padres mezcla permutaciones ocultas incompatibles y
  destruye la política. Selección + mutación asexual, como describe el
  concepto de la serie.
- **Rayos exactos con Numba.** Intersección directa rayo-vs-segmento
  (o rayo-vs-círculo en naves), compilada con `@njit` sin `parallel`
  para mantener determinismo. Sphere tracing descartado: es técnica de
  render por SDF, no de física; la intersección directa es más exacta
  y más simple en 2D.
- **Semilla fija, RNG aislado y entrenador con una sola fuente de verdad.**
  Todo el azar pasa por `np.random.default_rng(seed)`; nunca
  `np.random.seed` global. El entrenador deriva el seed de cada episodio
  como `semilla + max(1000, tam_poblacion) * generación + individuo`, así
  que la misma semilla reproduce bit a bit la misma corrida sin colisión
  incluso con poblaciones > 1000. El límite de pasos por episodio tiene
  una única fuente de verdad: `ambiente.max_pasos` (el CLI `--max-pasos`
  por defecto es `None` y usa el default propio de cada ambiente; pasar un
  entero explícito a `ejecutar_episodio`, `entrenar` o `--max-pasos`
  actualiza `ambiente.max_pasos`). Los checkpoints se escriben de forma
  atómica (`.npz` + `.json`) guardando población, generación, estado del
  RNG y configuración completa (`ConfigEvolucion`, `total_generaciones`,
  `max_pasos`, `semilla`, `ambiente`). Al reanudar con `--resume`, lo
  guardado manda y se imprime un aviso si algún flag CLI difiere; como
  excepción, `--generaciones` mayor que el total guardado se acepta con
  aviso como extensión explícita (un valor menor o igual distinto se ignora
  con aviso). Si un checkpoint antiguo no incluye configuración, se avisa y
  se usan los flags CLI.
- **Simulación desacoplada del render.** El motor produce aptitudes,
  telemetría y trayectorias (JSON); no dibuja nada. El video se hace
  después, a partir de los logs.

## Física del coche (resumen)

- Red 8→6→2 = 68 parámetros (60 pesos + 8 sesgos). Entradas: 7 rayos
  en [-85, -50, -22, 0, +22, +50, +85]° normalizados por R_max
  (3.5× el ancho de pista) + velocidad propia v/v_max.
- Salidas: dirección tanh(-1..1); consigna de velocidad sigmoid →
  v_target = v_min + sigmoid·(v_max − v_min), con v_min > 0 para que
  en la generación 1 todos los coches se muevan.
- La velocidad converge a v_target con inercia de primer orden
  (tau distinto para acelerar y frenar). Límite de adherencia lateral:
  |θ̇| ≤ min(ω_max, a_lat_max / max(v, ε)), y atenuación lineal de giro
  por debajo de `v_giro_ref = 8.0 m/s`: `factor_baja_vel = min(1, v /
  v_giro_ref)` (a `v_min = 2.0 m/s`, el giro efectivo es 0.55 rad/s y un
  giro en U tarda ~5.7 s en lugar de ~1.4 s; a `v >= 8 m/s` el giro es
  pleno). Sin el límite lateral la red jamás necesitaría aprender a frenar,
  y la atenuación con `v_giro_ref = 8.0` evita giros bruscos a baja
  velocidad que facilitarían dar la vuelta en U.
- dt = 1/60 fijo. Stall timeout: coche sin avance tras K pasos se
  elimina.
- Aptitud = avance monótono proyectado sobre la polilínea central
  (arc-length por checkpoints) + bonus por vuelta. NO se suma distancia
  recorrida bruta: eso premiaría hacer círculos. Además, la acreditación de
  progreso y de cruce de meta exige puerta de rumbo alineado con la
  tangente de la pista (`cos(rumbo − tangente) > 0`) y salto de proyección
  acotado (`Δs <= 5.0 m` en rama normal), manteniendo `_s_ultimo` congelado
  si el coche va en reversa; así no es posible farmear aptitud cruzando la
  meta hacia atrás y el stall (180 pasos) termina el episodio.

## Pista

- La pista por defecto es un diseño PROPIO en dos actos (curva rápida
  abierta + horquilla cerrada de 180°), construida con arcos y rectas
  con empalme C1, 411.04 m, 131 vértices. NO es un trazado real de F1.
- `Pista` soporta cargar una polilínea central desde JSON o CSV
  (`centro` + `semiancho`), para meter un trazado real de F1 después.
  Los muros son las polilíneas offset a ±semiancho.

## Telemetría

Por individuo y por generación: aptitud, v_max, t_aceleración (tiempo
de 0 a v_max: instante en que v alcanza por primera vez el 95% de la
v_max del episodio), t_frenada (tiempo desde v_max hasta caer a
v_min o al 25% de v_max; None si no frena), progreso (arc-length /
longitud de pista), pasos, más campos propios de cada ambiente.

## Otros ambientes

- **Cohetes** (7→8→2 = 82): gravedad, empuje con combustible, giro.
  Aptitud por distancia a la plataforma + velocidad de impacto +
  ángulo final, con shaping de aproximación para evitar empates a cero
  al inicio. Elitismo puro + mutación en dos escalas (fina y
  exploratoria, vía los exploradores de `ConfigEvolucion`).
- **Voladores** (6→6→1 = 49): impulso contra gravedad, 100 columnas.
  La columna 99 está en `x = 804 m`, por lo que a `VEL_X = 3 m/s`
  (`dt = 1/60`) se requieren 16 080 pasos para completarla; el límite por
  defecto es `max_pasos = 17000` (`x` máx. 850 m). Coste con los defaults:
  hasta `17000 pasos/episodio × población × generaciones`. El tramo final
  (`tramo_final_techo=True`, `N_COLUMNAS_TECHO_FINAL = 2`) coloca solo las
  2 últimas columnas (índices 98–99, columnas 99–100 en 1-based) pegadas al
  techo (`y = 17.5`), según el brief narrativo del atasco; las columnas
  0–97 siguen la regla normal. Se puede desactivar.
- **Serpientes** (10→8→4 = 124, candidata A, acciones absolutas):
  10 entradas documentadas en el código (cabeza, dirección, dirección
  relativa a la manzana, peligro en las 4 casillas adyacentes).
  Temporizador de hambre (100 pasos sin comer) para que dar vueltas
  no sea estrategia ganadora. Advertencia honesta: con semilla fija la
  secuencia de manzanas es siempre la misma; la red puede memorizar
  esa secuencia en vez de aprender a jugar.
- **Naves** (7→6→3 = 69): 7 rayos contra meteoritos (círculos),
  acciones izquierda/quieta/derecha por argmax. La lluvia acelera
  cada 5 s por escalones (velocidad de caída y frecuencia).

## Limitaciones conocidas

- **Muros en vértices bruscos (`Pista.muros()`).** El desplazamiento por
  promedio de normales deja la distancia perpendicular real al muro en
  `semiancho · cos(φ/2)`. En la pista por defecto (giro máximo ~6° por
  vértice) el estrechamiento es ~0.14 %, despreciable; en polilíneas
  arbitrarias cargadas desde JSON/CSV con esquinas pronunciadas, el muro se
  acerca a la línea central y el borde exterior puede autointersectarse.
- **Flag `aterrizado` en `Cohetes`.** `aterrizado` pasa a `True` ante
  cualquier contacto con el suelo (`y <= 0`), sin importar la posición
  horizontal ni la orientación; la calidad del aterrizaje se evalúa en la
  aptitud, que penaliza distancia a la plataforma, velocidad de impacto y
  ángulo final.
- **Rayos de `Naves` ciegos a muros laterales.** Los 7 rayos de `Naves`
  intersectan únicamente meteoritos circulares y no detectan los bordes
  laterales del mundo (donde la nave queda recortada por `clip`).
- **`reset(seed=None)` no determinista fuera del entrenador.** Llamar a
  `reset(seed=None)` directamente usa `np.random.default_rng(None)` (azar
  no reproducible), salvo en `Coches`. El determinismo bit a bit está
  garantizado solo pasando una semilla explícita o usando `entrenar()`.
- **`Coches.reset(seed)` no aleatoriza la salida.** La posición y el rumbo
  iniciales del coche son siempre deterministas en `s = 0`; el parámetro
  `seed` se acepta por compatibilidad con la interfaz `Ambiente` y solo
  inicializa `self._rng`.

## Rendimiento medido

En Magi (conda intel-python, Python 3.11.11, numba 0.68.1): un
episodio de coche con genoma aleatorio tarda ~12 ms tras el
calentamiento de Numba; 5 episodios ~0.06 s. El entrenamiento
completo de coches (200 × 27 generaciones) corre en el orden de
1–2 minutos en CPU.
