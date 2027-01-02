# Qwen4 H64 en RX 9070 XT · Fallo silencioso del 24 de diciembre de 2026

**Resultado histórico.** La primera ejecución falló en paridad y su intervalo
incluyó cero. Se conservó intacta. La [repetición con el motor corregido](QWEN_H64_REPLAY.md)
superó ambos criterios. El lanzador de aquel ensayo adoptó B. Para los
modelos publicados, sigue la [guía actual](../../docs/qwen4-mtp.md).

**Corrección sobre el entorno.** Los ejecutables de diagnóstico aislados
de esta primera investigación informaron de HIP 60551.38. El motor del
incidente usó 60450.10. La repetición posterior fijó la DLL original junto
al ejecutable y comprobó los módulos cargados. El parche y las instrucciones
de diagnóstico descritos aquí corresponden a la primera versión.

## Qué ocurrió

Se verificaron los 192 SHA-256 de los tríos de evidencia contra `files.json`
y se releyeron los 64 stdout. En `evidence/s2b4/3B.out`, último proceso de
BAAB, ya aparecen 64 líneas `T 0` en el calentamiento y otras 2.048 en las
cuatro peticiones. El primer ID esperado era 995. Cada petición terminó con
`DONE ... length` y el proceso salió con código 0. El primer B del bloque
coincidió con las referencias. También coincidieron los otros 63 calentamientos.
Los cinco fallos comparten un proceso. Contarlos como cinco incidentes
independientes exageraría la evidencia contra B.

| Petición | Prefill 3B (ms) | Mediana de las otras ejecuciones (ms) | Decode 3B (ms) |
|---|---:|---:|---:|
| Calentamiento | 182,7 | 1.298,8 | 53,2 |
| English0 | 15,7 | 1.211,5 | 390,0 |
| Spanish3 | 14,3 | 1.197,5 | 392,7 |
| code7 | 14,5 | 1.449,6 | 400,3 |
| math2 | 14,8 | 1.164,4 | 393,3 |

El reloj externo midió 0,41–0,42 s por petición medida. La actividad gráfica
muestreada al terminar fue del 1–2 %. Esto concuerda con una ejecución que
no realizó el trabajo habitual. Los datos no permiten localizar la primera
operación fallida. No se registraron logits ni trazas de cada kernel.
El escaso margen de memoria de Windows era común a ambos perfiles.
Ni ese margen ni la ausencia de eventos de Windows identifican la causa.

## Por qué el +8,31 % resulta engañoso

Con los 64 procesos intactos, 65.536 IDs por brazo y los tiempos de DONE
sumados en décimas de milisegundo, A tarda 773,2081 s y B 713,8965 s.
El remuestreo de ocho bloques emparejados, conservando ambas sesiones
(10.000 muestras, Random(9071)), reproduce el IC del 95 % de −3,9910 %
a +25,7286 %. B contó 2.048 IDs inválidos en 1,5763 s.

Hay además una fuente de variación mayor. El bloque 2 aporta 55,3557 s
de los 59,3116 s de diferencia neta. Solo `s1b2/3A` tardó 72,3700 s
en decodificar cuatro respuestas correctas. En cambio, sumando las dos
sesiones del bloque 4, B gastó 16,5556 s más que A pese a los ceros,
porque `s1b4/2B` también fue muy lento. Quitar el proceso fallido rompería
el emparejamiento. Se conservan todos los registros y el piloto de cuatro
prompts queda como antecedente exploratorio.

## Correcciones y límites

1. [Validador local](qwen_decode_512.py). Rechaza una respuesta íntegra
   de ceros aunque todas las ramas coincidan. Guarda `*.invalid.json` y
   el log, y aborta sin reintentar ni producir el resumen de velocidad.
   La comparación de IDs sigue siendo necesaria. Al reproducir los 320
   mensajes originales por separado en CPU rechazó exactamente los cinco
   de 3B. Se conservó sin editar el controlador independiente congelado.
2. Parche local de diagnóstico para
   [Caldera 42bbfe2](https://github.com/casanovaalonso/caldera/tree/42bbfe26265de9c16a4d6d0e4f149e8564c7c406).
   En `src/models/qwen4exp/decode/verify/common.hpp`, la memoria mapeada
   arranca a cero. Las rutas individual y por lotes comprobaban el estado
   de la sincronización y leían el ID sin verificar que se hubiera escrito
   en esa ventana. El parche marca con −1 cada fila esperada antes del
   lanzamiento y rechaza valores fuera de vocabulario tras sincronizar.
   Respeta las filas omitidas y el ID 0 escrito explícitamente.

Una escritura válida en rango puede seguir siendo incorrecta. En
`src/kernels/cuda/sampler.cu` (líneas 136–166) la selección greedy puede
devolver 0 en un empate plano o si ningún candidato supera −∞. Para
diagnosticarlo, activar `$env:BASALT_VERIFY_ZERO_LOGITS='1'` antes de
arrancar el binario parcheado. En la ruta individual greedy sin máscara,
sesgo ni historial de penalización, cada 0 activa una lectura directa de
la fila de logits que utilizó el muestreador. Se rechazan filas planas,
valores inválidos y un 0 que no sea máximo. La cabeza que descarta
candidatos puede usar −∞ en filas descartadas. El máximo debe ser finito.
La comprobación de escritura siempre está activa en ambas rutas del parche.
El diagnóstico opcional de logits no cubre lotes ni otros IDs.

## Verificación en CPU

El [cambio integrado en Caldera](https://github.com/casanovaalonso/caldera/commit/89631f5c44d253d16bfc7ec3ed37cac9829b7625) reemplaza el parche de diagnóstico.

La prueba de CPU pasó con escrituras omitidas, datos viejos, límites de
vocabulario, cero válido y filas omitidas. La suite Python `test_qwen*.py`
tuvo 116 pruebas superadas y dos omitidas.

## Diagnóstico en GPU del 24 de diciembre

Se usaron la misma RX 9070 XT, HIP 6.4, modelo y perfiles con sus hashes
originales. Cada proceso completo recibió el calentamiento y luego English0,
Spanish3, code7 y math2 con 128 IDs de entrada, temperatura cero, sin caché
de prompts ni especulación. La referencia de cada ID procede de
`s1b4/0A.out`. Se cotejaron 10.240 expertos residentes, dispositivo,
conteos, terminación y estados de salida. Los procesos fueron secuenciales.
Este diagnóstico no controla la actividad de escritorio ni fija el
presupuesto de memoria. El motor informó de 4.381 o 4.661 MiB libres.

### Fallos inyectados en GPU

Las variantes de prueba se enlazaron por separado. Solo se modificó el
punto de llamada a `sample_tokens` en `record_head.cpp` para cada inyección.
Las inyecciones no forman parte del parche ni del ejecutable de diagnóstico.
Se usó el calentamiento de B. Los registros identifican cada variante
mediante la primera letra después del número de ejecución.

| Variante | Intervención | Resultado observado |
|---|---|---|
| U | Omitir la llamada con el lector original | 64 ceros, DONE length, salida 0 |
| S y M | Omitir la llamada con el centinela | ERR en fila 0 con ID −1, salida 1, cero tokens |
| L | Poner a cero la fila antes del muestreo | ERR en posición 127, mínimo y máximo 0, salida 1, cero tokens |
| N | Llenar la fila con bytes 0xff | ERR en posición 127, 248.320 valores inválidos, salida 1, cero tokens |
| Z | Poner la fila a cero y el primer float a 0x3f3f3f3f | El motor acepta el máximo correcto en 0. El benchmark rechaza la secuencia frente a 995 y siguientes |

Una primera sonda (F) usó `copy_logits`, que puede recalcular la cabeza
antes de leerla. Detectó que 0 discrepaba del máximo, pero ocultó la fila
plana inyectada. La versión final usa una copia directa de la memoria
del dispositivo tras sincronizar. L y N comprueban esa distinción.

**Qué demuestra la inyección.** El lector original puede emitir ceros
y finalizar con éxito si falta la escritura. U tardó 639,4 ms en
decodificar el calentamiento, frente a 53,2 ms en el incidente.
Su prefill tardó 1.482,9 ms frente a 182,7 ms. Omitir únicamente el
muestreador no reproduce la anomalía de tiempo. Sigue abierta la causa
del fallo natural y no hay evidencia suficiente para atribuirlo a B.

### Cargas sin inyección

Las ocho ejecuciones completas cubrieron el original (O), el primer
centinela (G), la primera sonda (D) y la versión final (V), una vez con
cada perfil. Coincidieron los 16.896 IDs, incluidos los calentamientos.
Las versiones modificadas se enlazaron reutilizando los objetos sin cambios
del pin. El ejecutable final aislado es
`build/h64-guard-src/bin/basalt-h64-verified.exe`, con SHA-256
`6d6af8eaf1daa72d9628e738105c77413ccdcb53e0863b1a4435794103be5c51`.
Se mantienen el motor original y los perfiles predeterminados.

Con V se hicieron además ocho arranques independientes, solo calentamiento,
en orden BAAB ABBA. Los 512 IDs coincidieron. En total, los 16 procesos
sin inyección reprodujeron los 17.408 IDs de referencia. El fallo espontáneo
no reapareció. Las siete pruebas con inyección se contabilizan aparte.
La prueba en GPU usó un único slot. La ruta por lotes queda sin validar en GPU.

El [registro verificado](../../results/qwen4-caldera/h64-gpu-diagnostic.json)
incluye hashes, tiempos y errores de los 23 procesos. El archivo local
`build/h64-investigation/evidence.zip` reúne las salidas, los logs y los
scripts de diagnóstico. SHA-256 del archivo
`00d865b76e2a2c007b157c6b9ece368ec36e21013004533dd53c34b68ded52fe`.
Estas cargas reutilizan los mismos prompts y no validan una ventaja
de velocidad. Para ello se requiere una prueba independiente nueva.
