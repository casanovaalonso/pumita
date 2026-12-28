# Manual Qwen4 build and server setup for Windows

For an extracted kit, use [START and setup](pumita-windows.md). This page
is for developers with matching Pumita and Caldera H64 source checkouts.
Both routes serve the [same two Qwen4 files](pumita-models.md). Use one
environment and registry throughout a run.

## Existing installations

An existing official file can stay in place. The CLI checks its complete
size and digest. Use the alias for its layout even when the filename differs.

| Older filename | CLI name |
| --- | --- |
| `Qwen4-35B-A3B-Trellis-H64.basalt` | `qwen4:2.25` |
| `Qwen4-H64-Mixed-3x275.basalt` | `qwen4:2.75` |

## Prepare the build

Use the [Windows build prerequisites](pumita-build.md). From a developer
PowerShell in the Pumita checkout, with Caldera in `../caldera`, create a
fresh environment. Substitute the absolute root of your HIP 7.2.1 development
SDK. The following commands build the encoders and a dedicated Caldera H64
reader and package its Windows runtime.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: --require-hashes -r requirements/pumita-chat-win.lock
python -m pip install --no-deps .
$env:HIP_PATH = 'C:\SDKs\ROCm 7.2.1'
.\scripts\build_pumita.ps1 -Sdk $env:HIP_PATH -Python '.\.venv\Scripts\python.exe' -Caldera '../caldera' -Jobs 3 -Tag v0.7.3
pumita doctor
pumita models
```

Use the Caldera tag matching its CMake version. The native build driver
lives in `native/hip`. For a distribution ZIP or paired CPU and HIP checks
continue with [validation](pumita-validation.md).

## Download one pack

Use this command once to register the reader and the higher-precision pack.
Substitute `qwen4:2.25` for the smaller file. The CLI records the engine and
SDK location and checks the expected hashes. Repeat the same install command
to resume an interrupted transfer.

```powershell
pumita install qwen4:2.75 --caldera ../caldera
```

To use an existing matching file instead, add
`--offline --file 'D:\Models\Qwen4-H64-Mixed-3x275.basalt'` to that command.
Downloads from the standalone CLI default to `$HOME/.pumita/weights`.
An extracted kit normally stores them under its own `.pumita/weights`.
Use `pumita models` to see registered paths. Set `PUMITA_HOME` before the
first command if using a shared registry and keep that setting on restart.

## Select the physical GPU and verify

Check the name and PCI bus in `pumita doctor`. If multiple supported cards
appear, add `--device N` to the install and launch commands with the physical
HIP ordinal. Check the file, load the reader and run the pinned five-request
regression before relying on an official pack.

```powershell
pumita verify --mode integrity
pumita verify --mode load
pumita verify
pumita chat
```

Wait for the local web UI at http://127.0.0.1:8080/. Use Ctrl+C to stop the
server before launching another instance. For a custom 2.75 export follow
[local registration](pumita-windows.md#use-your-own-qwen4-275-export) with
`pumita` in place of `./pumita.cmd` and supply `--caldera ../caldera`.

## Chat over HTTP

```powershell
pumita serve --port 8081
```

Run [the two-turn example](pumita-api.md) from a second terminal at the
Pumita root. The same client works with the kit and the source environment.
Keep the service on loopback.

## Restart in a new terminal

Activate the same virtual environment from the original directory, restore
any custom `PUMITA_HOME` and run `pumita chat`. Registered files stay in place.
If the engine changed, register the new build and rerun verification.

## Troubleshooting

If a DLL check fails, confirm that the reader and SDK match the recorded
versions. If a download fails, check disk space and the file path in the
diagnostic. Preserve the logs for any mismatch in greedy token IDs.
The [archive guide](legacy-experiments.md) identifies the separate checkout
for older direct engine and Vulkan commands.
