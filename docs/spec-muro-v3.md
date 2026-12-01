# Muro v3 por árboles de decisión

El muro recibe las 13 entradas de `Coches.estado_muro()` y devuelve, en orden,
`llamar_pits`, `gas_objetivo_kg`, `tiempo_reparacion_s`, `cambio_ruedas`
y `compuesto`. Cada nodo compara una característica con su umbral. La rama
`si` se toma cuando el valor es mayor o igual al umbral. Un nodo con
`op=">"` exige que el valor sea estrictamente mayor. Cada hoja devuelve
un literal o evalúa una de las tres funciones de salida sobre el estado.

Se leen directamente el daño, el combustible en kg, la fracción de vida
restante de la rueda (`desgaste`) y la lluvia en mm/h. Las dos variantes
de vueltas restantes sustituyen `None` por infinito para combustible y
por 99 para ruedas y compuesto. El cambio temprano vale 1.0 si el desgaste
es menor que 0.75 y quedan al menos cuatro vueltas según la variante de
99. En los demás casos vale 0.0.

## Árboles y conteo

Los umbrales de llamada provienen de `HiperparametrosPits`. Con sus valores
por defecto, el mínimo de combustible es 25.0 kg por vuelta más 5.0 kg
de margen. Los límites de desgaste y daño son 0.6 y 0.7. La tabla 1
muestra las decisiones y sus hojas en el orden de evaluación.

| Árbol | Ramas y hojas | Decisiones | Hojas | Nodos |
| --- | --- | ---: | ---: | ---: |
| Llamar | Si el daño alcanza 0.7, llamar. Si el gas baja de 30.0 kg, llamar. Si el desgaste baja de 0.6, llamar. En otro caso, seguir. | 3 | 4 | 7 |
| Gas | Con cinco vueltas o más, pedir la capacidad del tanque. Con dos a cuatro, pedir el consumo por vuelta multiplicado por las vueltas restantes, más el margen. Con menos de dos, devolver los kg del estado. | 2 | 3 | 5 |
| Reparación | Si el daño alcanza 0.3, devolver el daño multiplicado por 10.0 s por unidad. Por debajo del umbral, devolver 0.0 s. | 1 | 2 | 3 |
| Ruedas | Si el desgaste baja de 0.6, cambiar. En otro caso, cambiar si el indicador de cambio temprano alcanza 0.5. | 2 | 3 | 5 |
| Compuesto | Con lluvia positiva, elegir medio. En seco, elegir duro desde ocho vueltas y blando con menos. | 2 | 3 | 5 |
| Total | | 10 | 15 | 25 |

*Tabla 1. Ramas y conteo del muro v3 con los umbrales por defecto.*

Las tres hojas calculadas de la tabla 1 devuelven el combustible para
las vueltas restantes, el combustible actual y los segundos de
reparación. El árbol de compuesto convierte la lluvia a `float` y toma
la rama húmeda si la precipitación es mayor que 0.0 mm/h.

## Tope combinado

Cada nodo de decisión o hoja vale una unidad. El motor 13→h→2 cuenta
pesos y sesgos, y se admite un máximo de 98 unidades entre motor y muro.
La tabla 2 muestra el presupuesto que `presupuesto_pits(h)` deja al muro
y el total al añadir 25 nodos.

| Ancho oculto h | Motor | Presupuesto del muro | Motor + muro v3 | Validación |
| ---: | ---: | ---: | ---: | --- |
| 4 | 66 | 32 | 91 | Pasa |
| 5 | 82 | 16 | 107 | ValueError |
| 6 | 98 | 0 | 123 | ValueError |

*Tabla 2. Validación del tope para los anchos admitidos por el motor.*

Se configura el despliegue del muro v3 con `n_oculta=4`, el ancho
admitido que cumple el tope. La escudería v5 conserva el muro v1 porque
sus seis neuronas ocultas consumen las 98 unidades.

## Integración escalar

`Carrera` usa el muro v1 por defecto y admite `muro="v3"` mediante
`ajustes_coches`. Para v3, `Coches` comprueba el presupuesto con
`validar_muro_v3(n_oculta)` al construirse y al reconfigurar el ancho
oculto. El método `decidir_muro()` construye los árboles con los umbrales
de pits del coche y su capacidad `F_max`, cuyo valor por defecto es
`Coches.F_MAX_DEFECTO` = 120.0 kg.

`paso()` comprueba la zona con la posición viva y consulta
`decidir_muro()`. La distancia hacia delante hasta la entrada puede
ser grande tanto dentro del carril como lejos de él. Si el árbol llama
a pits, se aplican el objetivo de recarga, el cambio de ruedas y la
habilitación de la reparación cuando `entrar_pits()` confirma la entrada.
La duración efectiva de la reparación se calcula con el coeficiente del
box y el daño al llegar. El compuesto se registra en `_muro_compuesto`.
Al reiniciar el coche v3 se recupera la estrategia configurada y se
restablece el compuesto medio.

En el camino escalar, `estado_muro()` se llama sin argumentos. La posición
de carrera, la diferencia con el primero y las vueltas restantes quedan
en `None`, por lo que el árbol pide tanque lleno. La capacidad se pasa
al construir el árbol y se conservan las 13 entradas del estado.
Pasar las vueltas restantes desde `Carrera` queda como trabajo futuro.

## Medición

Desde la raíz del repositorio se ejecuta
`PYTHONPATH=src python tests/medir_muro_v3.py`. Se simulan cuatro
autos independientes por muro, cada uno con semilla 42, hasta diez
vueltas en Mónaco con pits y daño habilitados. Se usa el autopiloto
escalar de `test_pits.py` en autos independientes. Se configura `h=4`
para v3 y se conserva el ancho por defecto `h=6` para v1.

Se suman las paradas completadas, los segundos de simulación en carril
y box, los kg cargados y las vueltas completadas. Se informa el daño
final medio por auto. Se cuenta una aplicación de la decisión v3 por
entrada efectiva al carril. Una decisión puede contar en varios
disparadores. La prueba verifica la correspondencia entre decisiones y
entradas en v3, así como las diez vueltas por auto en ambos muros.

La tabla 3 recoge la medición con cuatro autos por configuración. En
ambas configuraciones se completaron 40 vueltas y ocho paradas. Los
conteos por disparador corresponden al estado del coche al entrar
al carril.

| Muro | Paradas | Tiempo en pits (s) | Carga (kg) | Daño final medio | Vueltas | Decisiones v3 | Gas bajo | Desgaste bajo | Daño alto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 8 | 137.000 | 780.881 | 0.0000 | 40 | — | — | — | — |
| v3 | 8 | 137.400 | 679.924 | 0.0000 | 40 | 8 | 4 | 4 | 0 |

*Tabla 3. Medición escalar en Mónaco con autopiloto y semilla 42, con el
servicio en paralelo (recalibración pits ≤5 s, 2026-12-01). Los autos v3
montan el compuesto que eligen sus árboles (blando en esta medición).*
