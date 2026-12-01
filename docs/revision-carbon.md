# Revisión de código — neuro-engine v0.1.0 (dev, commit 85b70e5)

- **Revisor:** Rixuko (verificación independiente) + Carbon High (no disponible en esta pasada, ver nota).
- **Fecha:** 2026-11-29.
- **Alcance:** `src/neuro_engine/` completo (red, rayos, evolucion, ambiente, pista,
  entrenar, 5 ambientes), `tests/` (27 pruebas), `docs/notas-diseno.md`, README.md,
  `runs/coches-200-g27-s42/log.json` y las notas de diseño en Obsidian
  (`Proyectos/neuro-autos`, `neuroevolucion`, `cohetes/voladores/serpientes/naves-neuroevolucion`).
- **Método:** lectura completa del código; ejecución propia de las 27 pruebas;
  re-entrenamiento completo de coches (200×27, semilla 42) y comparación bit a bit
  con el log entregado; sondas propias en Magi (pista, conducción en reversa,
  voladores, telemetría). No se modificó código del repo.

> **Nota sobre Carbon High:** los tres pases de revisión con Carbon High
> (`gemini-4-carbon-high` vía agy en Skynet) no pudieron ejecutarse: la cuota
> individual de Carbon estaba agotada en el momento de la revisión
> (`RESOURCE_EXHAUSTED 429, Individual quota reached`, reseteo ~30 min).
> Por regla, un 429 es parada dura: no se reintentó ni se bajó de modelo.
> Los pases quedaron preparados para re-ejecutar cuando vuelva la cuota:
> prompts en Skynet `/tmp/revision-prompt-1.md` (núcleo), `-2.md` (coches+pista),
> `-3.md` (otros ambientes+entrenador), repo copiado en `/tmp/neuro-engine-review/`,
> lanzador `/tmp/run-carbon-review.sh`.
> El veredicto y los hallazgos de este informe son, por tanto, de verificación
> independiente del revisor, con evidencia reproducible (sondas en `/tmp/sonda-*.py`
> de Magi y re-entrenamiento en `/tmp/revision-coches-s42/`).

## Veredicto global

**NO LISTO PARA CERRAR.** Hay **1 hallazgo de severidad ALTA** (H1): la aptitud de
coches se puede farmear conduciendo la pista en sentido contrario — demostrado
de extremo a extremo con una sonda (un coche que da la vuelta tras una vuelta
legítima termina con aptitud 1266.0, por encima del mejor legítimo reportado,
1101.8, sin completar ninguna vuelta adicional). El cierre exige **cero
hallazgos altos**: H1 debe corregirse y cubrirse con una prueba de regresión
antes de cerrar.

Dicho esto, el resto del motor está en buen estado: el núcleo (red, rayos,
evolución) es correcto y determinista, la curva de aprendizaje reportada es
real (re-entrenamiento bit a bit idéntico), los 5 conteos de parámetros son
exactos, la pista verifica (131 vértices, 411.04 m) y los 4 ambientes no-coches
son implementaciones reales, no stubs. Los hallazgos medios son 6 y los bajos
13; ninguno bloquea por sí solo, pero M1 (voladores incompletable con los
defaults) y M2 (resume sin configuración) deberían corregirse en la misma
pasada que H1.

## Resumen de hallazgos

| Severidad | Cantidad |
|---|---|
| ALTA | 1 |
| MEDIA | 6 |
| BAJA | 13 |

## Mi corrida de pruebas (propia, Magi)

```
PYTHONPATH=src /home/rixuko/.conda/envs/intel-python/bin/python -m unittest discover -s tests
Ran 27 tests in 1.475s — OK
```

27/27, coincide con lo declarado en el README (1.5 s). Re-entrenamiento completo
de verificación (200 coches × 27 gens, semilla 42, max-pasos 1500):
curva **idéntica bit a bit** al log entregado (máx/media/mediana/mín/desviación
de las 27 generaciones y mejor genoma idénticos), 183.44 s frente a los 176 s
declarados (mismo orden; variación por carga de la máquina).

---

## Hallazgos de severidad ALTA

### H1. La aptitud de coches se farmea conduciendo en sentido contrario
- **Archivo:** `src/neuro_engine/ambientes/coches.py`, `paso()`, sección 5
  (progreso monótono y cruce de meta), líneas 238–254.
- **Problema:** el acumulador de progreso supone avance hacia adelante. La rama
  de cruce de vuelta y la guarda de ±20 m en la línea de salida/meta solo
  protegen el salto de `s` mientras `s > longitud - 20`. En cuanto un coche
  que va hacia atrás ha recorrido 20 m pasado la línea, la guarda cae y la
  rama normal acredita `s_total += s - _s_ultimo ≈ longitud - 20 ≈ 391 m`
  de golpe, sin haber avanzado hacia adelante. Después `s_total` decrece
  lentamente al seguir hacia atrás y el stall (180 pasos) congela la
  puntuación cerca del máximo.
- **Evidencia (sondas propias, reproducibles):**
  1. Coche colocado en `s = L-25` mirando hacia atrás, conduciendo recto:
     en el paso 0 `s_total` ya vale **386.0**; termina chocado con
     **aptitud 370.3, 0 vueltas** — mejor que el mejor legítimo de la
     generación 0 (318.8).
  2. Coche tras 1 vuelta legítima (aptitud 916.0, `s_total=416`, `_s_ultimo=5`)
     que da la vuelta y sigue la pista hacia atrás con pure pursuit: termina
     **aptitud 1266.0, `s_total=766.0`, 1 vuelta, estancado** — por encima
     del mejor legítimo reportado (1101.8) sin ninguna vuelta adicional.
  3. Un linaje que haga el giro en U al inicio puntúa ~316–385 según la
     velocidad hacia atrás (más lento = más puntuación, porque el stall
     tarda 3 s en congelar el marcador): sería élite en la generación 0.
- **Impacto:** la métrica central del motor (la aptitud) premia una conducta
  que no es conducir. La curva reportada es legítima (el mejor final tiene
  1500 pasos, sin estancamiento, progreso 1.464 = 1 vuelta + 46 %, coherente
  con conducción hacia adelante; la evolución no encontró el agujero en
  27 generaciones), pero cualquier corrida más larga o con otra semilla puede
  seleccionarlo, y el vídeo mostraría un "campeón" que va al revés.
- **Corrección sugerida:** acreditar avance solo con dirección: p. ej. calcular
  la tangente del segmento proyectado y sumar `Δs` únicamente si
  `cos(rumbo − tangente) > 0` (o rechazar saltos de `s` mayores de unos pocos
  metros salvo por la rama de cruce de vuelta, que a su vez debe exigir
  rumbo alineado con la tangente). Añadir prueba de regresión con las dos
  sondas (reversa desde salida y reversa tras 1 vuelta: aptitud ≤ 0 fantasma,
  o bien vueltas y `s_total` coherentes con avance hacia adelante).

---

## Hallazgos de severidad MEDIA

### M1. Voladores: completar las 100 columnas es imposible con los defaults
- **Archivo:** `src/neuro_engine/ambientes/voladores.py` (constantes y `__init__`),
  `src/neuro_engine/entrenar.py` (default `--max-pasos 600`).
- **Problema:** la última columna está en `x = 12 + 99·8 = 804 m` y `VEL_X = 3 m/s`,
  así que hacen falta **16 080 pasos** para completarla. El default del ambiente
  es `max_pasos = 6000` (x máx. 300 m, ~37 columnas) y el default del entrenador
  es 600 pasos (x máx. 30 m, ~3 columnas). El bonus de completar (+10) es código
  muerto con esos defaults.
- **Evidencia:** sonda con controlador heurístico (aletear bajo el hueco siguiente):
  6000 pasos, **37/100 columnas, x = 300.0, vivo, aptitud 37.38** — termina por
  `max_pasos`, no por muerte.
- **Corrección:** subir el default de `Voladores.max_pasos` a ≥ 16 100, o hacer
  el default de `--max-pasos` dependiente del ambiente, y documentar el coste
  (16 080 pasos/episodio × 200 × N generaciones).

### M2. El checkpoint no guarda la configuración evolutiva: el resume no es exacto
- **Archivo:** `src/neuro_engine/evolucion.py`, `guardar_checkpoint()` /
  `cargar_checkpoint()`; `src/neuro_engine/entrenar.py`, `main()` (`--resume`).
- **Problema:** el checkpoint guarda población + generación + RNG + meta
  `{ambiente, semilla, generacion}`, pero **no** `p_mut`, `sigma_ini`,
  `sigma_fin`, `decaimiento`, `n_elites`, `torneo_k`, `n_exploradores`,
  `escala_ini`, `max_pasos` ni el total de generaciones. `sigma_en()` depende
  del total de generaciones, así que reanudar con otro `--generaciones` cambia
  el plan de sigma; reanudar con otros `--p-mut`/`--sigma-*`/`--elites`/
  `--torneo` cambia silenciosamente la evolución. Población + RNG + generación
  sí se restauran exactamente (verificado por el test de checkpoint).
- **Corrección:** guardar la `ConfigEvolucion` completa + total + `max_pasos` en
  el JSON del checkpoint y validarlos (o al menos advertir) al cargar; el
  docstring ya advierte que el historial previo no se recupera, debe advertir
  también esto.

### M3. El tramo final de voladores dura 10 columnas, no 2 como dice el brief
- **Archivo:** `src/neuro_engine/ambientes/voladores.py`, `_generar_columnas()`.
- **Problema:** el tramo con huecos pegados al techo es `i >= int(0.9·n)` =
  columnas 90–99 (**10 columnas**). El brief de Obsidian
  (`voladores-neuroevolucion/README.md`) describe el arco del atasco como
  "dos huecos pegados al techo" / "columnas 95–100". `docs/notas-diseno.md`
  documenta 90–99, así que es una decisión consciente, pero diverge del brief
  y alarga 5× el atasco narrativo. La transición desde la columna 89 no tiene
  límite de salto (hasta 12.5 m de subida) — verificada alcanzable con aleteo
  sostenido (7.5 m/s), así que no es un bloqueo físico, solo desviación de diseño.
- **Corrección:** decidir con Francisco (2, 6 o 10 columnas) y dejar el número
  en una constante con el porqué; si se quedan 10, corregir el brief.

### M4. Doble `max_pasos`: el del constructor del ambiente y el de `ejecutar_episodio`
- **Archivo:** `src/neuro_engine/ambiente.py`, `ejecutar_episodio()`;
  `src/neuro_engine/ambientes/coches.py` (`max_pasos=1500` en `__init__`),
  resto de ambientes; `src/neuro_engine/entrenar.py` (`--max-pasos`).
- **Problema:** hay dos mandos con el mismo nombre. `terminado()` usa
  `self.max_pasos` (p. ej. 1500 en Coches) y el bucle de `ejecutar_episodio`
  usa su parámetro `max_pasos` (default 600). El límite efectivo es el mínimo
  de ambos, y el CLI solo alimenta el del bucle. Con los defaults, un episodio
  de coches termina por agotamiento del bucle (600 pasos) con `terminado() ==
  False`. El atributo del ambiente es casi inerte en los entrenamientos.
- **Corrección:** una sola fuente de verdad (p. ej. `ejecutar_episodio` usa
  `self.max_pasos` cuando su argumento es `None`) y documentar cuál manda.

### M5. La atenuación de giro a baja velocidad es código muerto con los defaults
- **Archivo:** `src/neuro_engine/ambientes/coches.py`, `paso()`, sección 2.
- **Problema:** `factor_baja_vel = min(1, v/2)` con `v_min = 2` vale siempre 1.0
  en la configuración por defecto: el coche nunca va lo bastante despacio para
  que atenúe. La afirmación de diseño "sin giro sobre el eje parado" descansa
  en `v_min > 0`, no en el factor; y con `v_min = 2` el coche gira a 2.2 rad/s
  (radio de giro ~0.9 m, giro en U en ~1.4 s), que es justo lo que hace viable
  el exploit H1. El test `test_giro_atenuado_a_velocidad_baja` usa `v_min=0.2`,
  una configuración que no se usa en producción.
- **Corrección:** documentar que el factor solo actúa con `v_min < 2`, o
  reconsiderar `v_min` / el radio de giro mínimo; en cualquier caso, el test
  debería cubrir también la configuración por defecto.

### M6. Cobertura de pruebas: los puntos críticos no tienen test
- **Archivo:** `tests/` (27 pruebas, todas en verde).
- **Problema:** no hay pruebas para: conteo de vueltas / conducción en reversa
  (justo H1), stall, geometría de la pista (cierre, longitud 411.04, C1),
  `t_aceleracion`/`t_frenada`, rayo en vértice exacto, rayo-círculo (naves),
  resume de extremo a extremo (solo guardar/cargar checkpoint), aptitud de
  aterrizaje de cohetes ni tramo final de voladores.
- **Corrección:** añadir al menos: reversa (H1), stall, pista por defecto
  (longitud/vértices/cierre), y resume con `entrenar()` (comparar historial
  con y sin checkpoint intermedio).

---

## Hallazgos de severidad BAJA

### L1. Dos inicializadores de genoma inconsistentes
- **Archivo:** `src/neuro_engine/red.py`, `genoma_aleatorio()` (pesos N(0,0.7),
  sesgos N(0,0.1)) vs `src/neuro_engine/evolucion.py`, `inicializar_poblacion()`
  (todos los genes N(0,0.7)).
- El entrenamiento usa el segundo; el primero solo se usa en tests. Sesgos
  iniciales 7× mayores de lo documentado → tanh más saturada en gen 0.
  Unificar o documentar cuál es el canónico.

### L2. Telemetría de coches: lista `_hist_v` sin cota y variable muerta
- **Archivo:** `src/neuro_engine/ambientes/coches.py`, `paso()` sección 4.
- `_hist_v` añade un flotante por paso (≤1500/episodio, irrelevante en la
  práctica pero sin cota explícita); `v_tras_max` se escribe y nunca se lee.
  Limpiar.

### L3. `Pista.muros()`: el muro se estrecha en vértices de giro brusco
- **Archivo:** `src/neuro_engine/pista.py`, `muros()`.
- El desplazamiento por promedio de normales deja la distancia real al muro en
  `semiancho·cos(φ/2)`. Para la pista por defecto (giro máx. 6°/vértice) el
  estrechamiento es ~0.14 %, despreciable; para polilíneas arbitrarias con
  esquinas el muro se acerca y por fuera puede autointersectarse.
  Documentar la limitación para pistas cargadas por JSON/CSV.

### L4. Mensaje de error incoherente en `Pista.__init__`
- **Archivo:** `src/neuro_engine/pista.py`, `__init__`.
- El chequeo `pts.shape[0] < 2` lanza "requiere al menos 8 vértices"; el
  chequeo real de 8 ocurre tras la limpieza. Corregir el mensaje.

### L5. Serpientes: el sensor de peligro marca la cola como peligrosa
- **Archivo:** `src/neuro_engine/ambientes/serpientes.py`, `observacion()`.
- `ocupadas = set(self.cuerpo)` incluye la cola, que se libera este paso si no
  come. Falso positivo que mete ruido en la observación. Menor; documentarlo
  o excluir la cola cuando no come.

### L6. Cohetes: `aterrizado` cuenta cualquier contacto con el suelo
- **Archivo:** `src/neuro_engine/ambientes/cohetes.py`, `paso()` y `telemetria()`.
- Aterrizar a 80 m de la plataforma o boca abajo cuenta como `aterrizado`; la
  aptitud lo penaliza (puede salir negativa), así que no es un exploit, pero el
  nombre del flag y el docstring de telemetría ("dentro de los límites") inducen
  a error. Además `self.t_aceleracion = None` se asigna en cada paso sin efecto.
  Renombrar el concepto (p. ej. `toco_suelo`) o documentarlo.

### L7. Naves: colisión estricta y rayos ciegos a los muros
- **Archivo:** `src/neuro_engine/ambientes/naves.py`, `paso()` y `observacion()`.
- La colisión usa `<` estricto (tocar exactamente no cuenta; irrelevante en
  flotante, pero asimétrico con el rayo, que devuelve 0.0 dentro del círculo).
  Los rayos no detectan los muros laterales (documentado): una nave pegada a la
  pared es ciega a ella. Limitación conocida; dejar constancia en el README si
  el vídeo la muestra.

### L8. Tolerancia de paralelismo absoluta en `rayo_segmento`
- **Archivo:** `src/neuro_engine/rayos.py`, `_TOL_PARALELO = 1e-12`.
- Correcta a la escala de la pista (segmentos 1.6–60 m), pero es absoluta:
  con segmentos mucho más largos clasificaría mal rayos casi paralelos.
  Escalar la tolerancia con la longitud del segmento si el motor se reutiliza
  a otra escala.

### L9. `seed_ep` colisiona si la población supera 1000
- **Archivo:** `src/neuro_engine/entrenar.py`, `entrenar()`.
- `seed_ep = semilla + 1000·g + i`: con `tam_poblacion > 1000` dos individuos
  de generaciones distintas comparten semilla de episodio. No hay validación
  que lo impida. Validar `tam_poblacion <= 1000` o usar un multiplicador mayor.

### L10. Escritura de checkpoints no atómica
- **Archivo:** `src/neuro_engine/evolucion.py`, `guardar_checkpoint()`.
- `np.savez` escribe directo y el JSON se abre con `"w"` (trunca): un corte
  entre ambas escrituras deja un par `.npz`/`.json` inconsistente.
  Escribir a temporal + renombrar.

### L11. `ConfigEvolucion` valida poco
- **Archivo:** `src/neuro_engine/evolucion.py`, `__post_init__()`.
- No valida `torneo_k >= 1` (con 0, `seleccionar_padre` rompe en `argmax` de
  un arreglo vacío), ni el valor de `decaimiento` (solo `sigma_en` lo
  comprueba), ni `sigma_ini >= sigma_fin`. Mover las validaciones al constructor.

### L12. `reset(seed=None)` es no determinista fuera del entrenador
- **Archivo:** `src/neuro_engine/ambientes/cohetes.py`, `voladores.py`,
  `serpientes.py`, `naves.py` (`reset()`).
- Con `seed=None` cada `reset` crea `default_rng(None)` (azar real). El
  determinismo solo está garantizado vía `entrenar`, que siempre pasa semilla.
  Coches no tiene este problema (salida fija). Documentarlo en la interfaz
  `Ambiente.reset` para que nadie evalúe "a mano" esperando reproducibilidad.

### L13. `Coches.reset(seed)` acepta una semilla que no usa
- **Archivo:** `src/neuro_engine/ambientes/coches.py`, `reset()`.
- La salida es siempre `s = 0` (documentado) y la semilla solo inicializa
  `self._rng` "para uso futuro". Aceptable, pero un usuario que espera
  episodios distintos por semilla en coches se llevará una sorpresa.
  Ya está documentado en el docstring; no requiere cambio de código.

---

## Verificado sin hallazgos (con evidencia)

- **Conteos de parámetros exactos:** 8→6→2 = 68, 7→8→2 = 82, 6→6→1 = 49,
  10→8→4 = 124, 7→6→3 = 69 (verificados a mano y por `test_arquitecturas_esperadas`).
- **Pista por defecto:** 131 vértices, 411.0424 m, giro máx. 6°/vértice,
  segmentos 1.68–5.17 m, 262 segmentos de muro, sin autointersección
  (distancia mínima entre vértices no adyacentes 3.34 m, vértices 57/59 en la
  horquilla). Coincide con README y notas.
- **Determinismo:** re-entrenamiento completo bit a bit idéntico (curva y mejor
  genoma); `@njit` sin `parallel`; `argsort` estable; torneo con desempate por
  menor índice; sin RNG global en el camino de entrenamiento; `set` solo para
  pertenencia en serpientes (la lista de libres se construye por `range`).
- **Curva de aprendizaje plausible y coherente con el log:** gen 0 máx 318.8,
  gen 3 máx 971.2 (primera vuelta: 500 + 471.2), gen 26 máx 1101.8; mediana
  gen 6→7 de 402.5 a 931.4 (+529 ≈ bonus 500 al completar la primera vuelta);
  máx monótono no decreciente (elitismo); `t_aceleracion` 1.8 s coherente con
  `tau_acel` 0.6 y `v_max` 24.7; 200×27 episodios en ~180 s (~34 ms/episodio).
- **Ray casting:** casos perpendicular/diagonal/paralelo/detrás cubiertos por
  tests y revisados en código; impacto en vértice con `u ∈ [0,1]` inclusivo y
  mínimo sobre segmentos lo resuelve sin duplicar; truncado a `R_max` correcto.
- **Límite de adherencia lateral sí obliga a frenar:** en la horquilla (R=16 m)
  `v² ≤ a_lat·R = 288` → `v ≤ 16.97 m/s < v_max 25`. Sin el límite no haría
  falta frenar; con él, sí.
- **Stall:** 180 pasos = 3 s sin ≥1 m de avance en `s_total`; correcto para
  conducción hacia adelante.
- **`accion_desde_salida`:** salida lineal + `tanh`/`sigmoid` por ambiente es la
  decisión correcta (la red aplica una sola activación por capa); `sigmoid`
  estable en ambos ambientes; documentado en código y notas.
- **Cohetes viable:** T/W = 22/9.8 = 2.24; quemar ~4 s a tope para frenar una
  caída libre de 120 m frente a 8.33 s de combustible disponible; consumo
  cortado a 0 sin combustible.
- **Serpientes correcto:** giro opuesto ignorado, cola liberada al no comer,
  tablero lleno a 97 manzanas, hambre 100 pasos ⇒ sobrevivir sin comer da
  como mucho 10 puntos < 100 de una manzana (el "truco de dar vueltas" no domina).
  Advertencia de memorización de secuencia con semilla fija honesta y explícita.
- **Naves correcto:** `rayo_circulo` exacto (origen dentro → 0.0, tangencia,
  discriminante); oleadas cada 5 s con topes; `meteoritos_esquivados` no cuenta
  impactos; aptitud = pasos de supervivencia.
- **Checkpoint guarda/carga:** población, generación y secuencia futura del RNG
  exactas (test `test_guardar_y_cargar_checkpoint`).
- **Los 5 ambientes son reales:** física, sensores, aptitud y telemetría
  propios en los cinco; ninguno es stub (smoke test de los 4 + episodio de
  coches en verde).
- **Seguridad:** sin hallazgos — `np.load` sin `allow_pickle`, `json.load`
  estándar, sin `eval`/`exec`, rutas solo desde CLI local, sin secretos.

## Archivos y reproducción

- Informe: `docs/revision-carbon.md` (este archivo).
- Sondas (Magi, `/tmp/`): `sonda-pista.py`, `sonda-reversa.py`,
  `sonda-reversa2.py`, `sonda-reversa3.py`, `sonda-vol.py`, `compara-log.py`.
- Re-entrenamiento de verificación (Magi): `/tmp/revision-coches-s42/log.json`.
- Pases Carbon pendientes (Skynet): `/tmp/revision-prompt-{1,2,3}.md`,
  `/tmp/neuro-engine-review/`, `/tmp/run-carbon-review.sh`.
