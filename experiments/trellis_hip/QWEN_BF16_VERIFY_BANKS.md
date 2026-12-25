# Comparación de bancos con disco limitado

`qwen_bf16_verify_banks.py` usa una carpeta de salida dedicada y vacía. Captura y codifica una capa, comprueba el SHA-256 del banco generado frente al manifiesto y al archivo histórico, guarda un recibo y elimina únicamente los temporales de esa capa cuyo contenido coincide con sus recibos. Conserva los dos estados residuales alternos y los JSON de captura. Nunca escribe en el directorio histórico. El flujo normal mantiene sus guardas y no utiliza este controlador.

Ejemplo desde la raíz del repositorio en PowerShell. Ajusta las rutas y el ordinal de la GPU. `$python` debe ser el ejecutable de un entorno que pueda importar las dependencias del controlador y las del profesor; el controlador establece el `PYTHONPATH` del profesor con `--teacher-runtime` y el SDK. `$encoder` señala el directorio de producción `build/trellis-hip/qwen-quality/hip721/refined`, que debe contener `trellis_tiled.dll`.

```powershell
$python = 'C:/ruta/al/entorno/Scripts/python.exe'
$modelo = 'C:/ruta/al/modelo-BF16'
$historico = 'C:/ruta/al/resultado-historico'
$salida = 'C:/ruta/a/una-carpeta-nueva-y-vacia'
$teacher = 'C:/ruta/build/torch721'
$hip = 'C:/ruta/build/py721/_rocm_sdk_devel'
$encoder = 'C:/ruta/al/repositorio/build/trellis-hip/qwen-quality/hip721/refined'
$comunes = @('--root', $modelo, '--out', $salida,
    '--existing-banks', "$historico/banks", '--corpus-export', "$historico/corpus",
    '--teacher-runtime', $teacher, '--hip', $hip, '--encoder', $encoder,
    '--encoder-device', '0', '--batch', '16')
& $python -EBs experiments/trellis_hip/qwen_bf16_verify_banks.py @comunes --stop 1
if ($LASTEXITCODE) { throw 'Falló la verificación de la primera capa' }
& $python -EBs experiments/trellis_hip/qwen_bf16_verify_banks.py @comunes --stop 2
```

`--stop` es un límite exclusivo: `1` verifica la capa 0 y `2` reanuda y añade la capa 1. Para continuar, repetir con un límite mayor, hasta 40. Al reanudar se comprueban los recibos, el manifiesto y cada banco histórico ya comparado, la cadena de capturas, el estado residual más reciente y la identidad de archivos fijada en el marcador. Un fallo detiene el proceso y preserva los datos para su inspección. No modificar la carpeta de trabajo durante la ejecución. El espacio máximo depende de los parciales del profesor: pueden coexistir dos estados residuales y el nuevo estado parcial, además de una captura y un banco. El controlador exige al menos 6 GiB libres antes de cada capa. Las pruebas CPU simuladas no acreditan el barrido completo en GPU.

## Limpieza de temporales después de validar

Cuando ya se hayan verificado las 40 capas, inspecciona el conjunto de
archivos que se podrían retirar del directorio histórico. Conserva los
originales BF16 hasta cerrar la validación. Ejecuta la aplicación sin
otros procesos trabajando en estas carpetas y revisa el recibo.

```powershell
$cache = 'experiments/trellis_hip/qwen_bf16_cache.py'
& $python -IB $cache --out $historico --verified $salida
if ($LASTEXITCODE) { throw 'No se ha validado la limpieza' }
& $python -IB $cache --out $historico --verified $salida --apply
```

La primera orden solo inspecciona. La segunda toma el bloqueo y registra
los archivos, tamaños y SHA-256 antes de retirarlos. Sin `--verified`
solo se consideran los dos estados intermedios de una referencia completa
que ya dispone de hidden.bf16 verificado. Para retirar los temporales de
calibración hacen falta los 40 bancos físicos y una reproducción independiente
que coincida con ellos, las entradas, rutas y estados residuales. Se mantienen
los bancos, los modelos, el corpus y los recibos. Repetir una codificación a
partir de las activaciones eliminadas requiere volver a capturarlas desde
BF16 en un directorio nuevo. Un directorio depurado queda como evidencia de
una ejecución terminada, no como punto de reanudación parcial.
