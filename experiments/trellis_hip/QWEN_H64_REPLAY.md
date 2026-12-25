# Qwen4 H64 en RX 9070 XT · Repetición del 24 de diciembre de 2026

**Frecuencia B pasa a ser el perfil predeterminado del lanzador local.**
Con el mismo ejecutable corregido en los dos brazos, B ahorró 22,4422 s
de decodificación para 65.536 tokens. El rendimiento subió un 3,43 %.
El intervalo emparejado del 95 % fue de +1,99 % a +4,77 %.
Los 64 procesos terminaron con código 0 y los 135.168 IDs coincidieron
con las referencias anteriores, incluidos 4.096 de calentamiento.

## Reproducción histórica con HIP 6.4

Desde la raíz del repositorio en este equipo, el [lanzador](serve_qwen_h64.py)
inicia el servidor de entrada y salida estándar de Basalt. Usa el modelo
H64, la tarjeta HIP 1 visible como 0 y contexto 1024. Requiere los binarios
locales validados. Los ejecutables y el modelo no se distribuyen en este repositorio.
Para otra compilación se puede seguir la [guía del perfil](QWEN_PLACEMENT.md#try-the-frequency-profile).
Con `--control` selecciona A. Con `--verify-model` lee
también el modelo completo para comprobar su SHA-256 antes de arrancar.

```powershell
& .venv-agent/Scripts/python.exe experiments/trellis_hip/serve_qwen_h64.py --legacy-64
```

El lanzador comprueba el tamaño del modelo y los hashes del motor, perfil
y bibliotecas. Se probaron ambos modos con un calentamiento real de 64 IDs.
Los valores predeterminados del ejecutable original de Caldera se conservan.

## Resultados

| Grupo | A tok/s | B tok/s | Cambio |
|---|---:|---:|---:|
| Conjunto | 96,8850 | 100,2097 | +3,43 % |
| Sesión 1 | 97,3057 | 101,2250 | +4,03 % |
| Sesión 2 | 96,4680 | 99,2146 | +2,85 % |
| Inglés | 101,7042 | 99,1688 | −2,49 % |
| Español | 101,7246 | 101,2837 | −0,43 % |
| Código | 91,1986 | 99,8968 | +9,54 % |
| Matemáticas | 93,8256 | 100,5137 | +7,13 % |

B ganó en 18 de 32 prompts, incluidos los ocho de código y los ocho
de matemáticas. Perdió en los ocho de inglés. Los extremos fueron code4
(+15,75 %) y English0 (−10,92 %). Se mantuvieron ocho solicitudes con
desviaciones superiores al 10 % de la mediana de su prompt. Al incluir la
lectura del prompt, el rendimiento pasó de 77,26 a 79,21 tok/s (+2,53 %).
La lectura media tardó 1.333,3 ms con A y 1.345,8 ms con B. El arranque
acumulado fue de 363,36 y 363,98 s. Las dos sesiones duraron en conjunto
44 min 13 s, incluida la pausa. [Tabla por prompt](../../results/qwen4-caldera/h64-replay-rates.md).

El proceso del [incidente original](QWEN_H64_INCIDENT.md), `s2b4/3B`,
devolvió esta vez 995 como primer ID y 2.112 IDs correctos. El calentamiento
tardó 642,6 ms en decodificar. Las cuatro generaciones tardaron entre
5.014,8 y 5.056,3 ms cada una. La actividad gráfica medida tras cada
solicitud fue del 95–96 %. El fallo espontáneo no reapareció. Sigue sin
identificarse qué causó la caída simultánea de actividad, prefill y decode
en la ejecución histórica. Esa ejecución permanece invalidada.

## Corrección y pruebas previas

El [parche completo](https://github.com/casanovaalonso/caldera/commit/89631f5c44d253d16bfc7ec3ed37cac9829b7625) se aplica directamente a
[Caldera 42bbfe2](https://github.com/casanovaalonso/caldera/tree/42bbfe26265de9c16a4d6d0e4f149e8564c7c406).
Sustituye el parche de diagnóstico anterior. En HIP el muestreador greedy
escribe en VRAM y el grafo copia el resultado al host en el mismo flujo.
Se inicializan ambos extremos a −1 en cada ventana. Se rechazan resultados
ausentes o fuera de rango y fallos de preparación del grafo. Para un ID 0
en greedy simple, se lee la fila original y se comprueba que exista un
máximo válido en 0. Se aplica a ejecución individual y por lotes. La ruta
de muestreo con temperatura o penalizaciones queda fuera de esta garantía.

1. Se reconstruyó B con los 262.144 tokens de calibración y las 40 capas.
   Coincidieron todos sus bytes. Se comprobaron los 10.240 pares y su
   índice inverso en ambos perfiles.
2. Se compilaron las seis unidades modificadas con Clang e HIP 6.4 y se
   enlazaron con los objetos restantes del pin original. Se probó el lector
   en C++ y pasaron 121 pruebas de Python antes de medir. Tras añadir dos
   comprobaciones del lanzador y del cálculo, pasaron 123 sin omisiones.
3. En GPU, omitir la escritura o la copia, forzar una fila plana o llenar
   la fila de NaN produjo error antes de emitir un ID. Un error simulado
   de sincronización impidió READY. El motor aceptó un 0 que era máximo
   legítimo y el comparador detectó la divergencia contra el texto esperado.
4. Se detectó que Windows cargaba HIP 60551.38 en los primeros diagnósticos.
   Se repitieron los controles con la DLL 60450.10 original junto al motor
   y se verificaron los hashes de amdhip64_6, hipblaslt y amd_comgr_2.
   El [control previo](../../results/qwen4-caldera/h64-preflight.json)
   recoge estas pruebas con 60450.10.
5. Tres ejecutables instrumentados compararon el lector original con A y
   el corregido con B y A. Las 19 filas que leyó el muestreador
   (4.718.080 valores FP32 por ejecución) coincidieron bit a bit. Se
   muestrearon los offsets 0, 32 y 63 del calentamiento y de los cuatro
   prompts afectados, más el 511 de cada prompt medido. No se compararon
   todos los logits del estudio. Con dos solicitudes simultáneas, las
   tres configuraciones reprodujeron los 512 IDs de referencia por proceso,
   con repetición e intercambio de ranuras.

## Diseño y evidencia

El motor sin sondas fue idéntico en A y B. SHA-256
`93a6f6a69b801d3f65433e59bce4f1adb710ca85c3f88fa0b9c24442b7025dc4`.
Se reutilizaron el calendario, los 32 prompts, el calentamiento y la regla
originales. Es una repetición sobre entradas conocidas. La referencia se
fijó antes de medir usando todas las ejecuciones A anteriores concordantes.
El controlador comprueba cada respuesta y detiene la prueba si falla.
No hubo reintentos ni exclusiones. Cada brazo tuvo 32 procesos y 128
peticiones medidas de 512 tokens. La tasa divide tokens totales por segundos
totales de decode. Se remuestrearon ocho bloques 10.000 veces con semilla
9071, manteniendo las dos sesiones juntas. Las dos ganancias fueron positivas
y el límite inferior fue positivo. El margen local de Windows fue cero
en 61 procesos pese a que el motor informó de 10.240 expertos residentes.
La incertidumbre cubre estos bloques en una tarjeta y esta configuración.

El [resultado independiente](../../results/qwen4-caldera/h64-replay.json)
se obtuvo leyendo los flujos originales y comprobando los 192 archivos.
El archivo local `build/h64-pinned/H64-evidence.zip` incluye pruebas,
parche, registros, filas de logits y los scripts de la ejecución.
SHA-256 `40865dfd29be7421a4392a22affec7d9fe8e73046f86d6d9784e237ae5a96642`.
Para revisar la medición sin GPU desde la raíz del repositorio se puede
usar el directorio original o el mismo directorio extraído del ZIP.

```powershell
& .venv-agent/Scripts/python.exe -B experiments/trellis_hip/qwen_h64_replay_check.py build/h64-pinned/repeat/evidence
```
