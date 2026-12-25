# Pumita on Windows · first run

Use this page with the **extracted local Windows kit**. This is a development
build for a single RX 9070 XT (gfx1201), Windows x64, CPython 3.12 x64, PowerShell
7.3+ and AMD's ROCm/HIP **7.2.1 development SDK**. The tested host has 32 GiB
of RAM. A Radeon driver alone does not include that SDK. The kit contains a
Python wheel, native encoders, Caldera reader and web server. Models, Python,
the driver and AMD libraries are separate.

Only use a trusted kit. Compare the ZIP SHA-256 with the value supplied by
the builder. Extract to a short, writable, permanent path. Open PowerShell
there, in the folder containing `setup.ps1`. Replace the SDK example with
the directory that contains `bin/hipInfo.exe` and `include/hip/hip_version.h`.

## I want to quantize experts

```powershell
./setup.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1'
./pumita.cmd example demo
./pumita.cmd calibrate demo --output stats.json
./pumita.cmd plan stats.json --bpw 2.75
./pumita.cmd quantize demo --calibration stats.json --bpw 2.75 --encoder-dir encoders --output demo-out
./pumita.cmd verify demo-out
```

The example uses routed synthetic activations and eight experts. The final
check should return `verified: true` and eight experts. Reuse the same arguments
to resume an interrupted job. Use a fresh output directory for a new plan.
In a new shell, set `$env:HIP_PATH` to your SDK root if you did not register a
chat model. The quantizer does not require the server or a model download.

## I want to chat

Choose one pack. **2.25** downloads 25.32 GB. **2.75** downloads 27.34 GB
and uses more video memory for the routed experts. The following command
installs the Python dependencies in a private environment, verifies them,
registers the local engine and downloads the selected model to the user cache.

```powershell
./setup.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1' -Pack 2.75
./pumita.cmd verify
./pumita.cmd chat
```

Already have the model? Add `-Model 'D:\Models\Qwen4-H64-Mixed-3x275.basalt'`
to the setup command. The original filenames work. The file stays in place.
For offline installation also pass `-Wheelhouse PATH` pointing to wheels
matching the supplied Windows lock. Setup copies the verified AMD HIP runtime
from your SDK beside the engine. A conflicting local DLL causes a failure.

After setup only **`./pumita.cmd chat`** is needed. The web interface opens on
this computer at http://127.0.0.1:8080/ after the model loads. Press Ctrl+C to
stop. Use `./pumita.cmd serve --port 8081` for the HTTP API without a browser.
Use `./pumita.cmd models` to list registered files or
`./pumita.cmd install 2.25` to add and select another pack.

## Use your own Qwen4 2.75 export

After checking the export against your quality controls, pin its local digest.
Keep the same SDK and Caldera settings as for a published pack.

```powershell
$path = ".\my-qwen4.basalt"
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash
.\pumita.cmd install local --file $path --sha256 $digest
.\pumita.cmd serve
```

This checks for changes on subsequent launches. It cannot certify the model's
origin or quality. The published `verify` and `benchmark` panels require an
official pack. Use `verify ARCHIVE_DIRECTORY` for the raw expert archive.

## If something goes wrong

- Run `./pumita.cmd doctor` to see the SDK, GPU bus and available disk space.
  If multiple supported cards are listed, pass `--device N` to the launch command.
- The model is hashed before launch. A large file on a slow disk may take time.
  An interrupted download resumes from its partial file if the server supports
  range requests. Check the file path in the error before moving a bad partial.
- A parity failure is a failed regression. Save the evidence path printed by
  `verify`. Do not replace its logs. The command checks five fixed requests.
  This does not establish logit equality or benchmark quality.
- State lives under `$HOME/.pumita` unless `PUMITA_HOME` was set before setup.
  Removing the kit removes its Python environment. Separately registered
  weights and the model cache remain. Re-run setup after moving the kit.
