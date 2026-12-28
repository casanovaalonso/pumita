# Pumita on Windows · first run

Use this page with the **extracted local Windows kit**. This is a development
build for a single RX 9070 XT (gfx1201), Windows 11 x64, CPython 3.12 x64, PowerShell
7.3+ and AMD's ROCm/HIP **7.2.1 development SDK**. The tested host has 32 GiB
of RAM. A Radeon driver alone does not include that SDK. The kit contains a
Python wheel, native encoders, Caldera reader and web server. Models, Python,
the driver and AMD libraries are separate.

Only use a trusted kit. Compare the ZIP SHA-256 with the value supplied by
the builder. Extract to a short, writable, permanent path. Open PowerShell
there, in the folder containing `setup.ps1`. Replace the SDK example with
the directory that contains `bin/hipInfo.exe` and `include/hip/hip_version.h`.
If the SDK is on `PATH`, run `Get-Command hipInfo.exe -All` to locate the
installed versions. The SDK root is the directory above `bin`. Otherwise,
look for both files in File Explorer. If `$env:HIP_PATH` points to an older
installation, use `-Sdk` to select the 7.2.1 root for this kit. Setup checks
the required files before creating the Python environment.

[Compare models](pumita-models.md) · [HTTP and streaming](pumita-api.md)

## Set up the kit

```powershell
./setup.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1'
./pumita.cmd doctor
./pumita.cmd models
```

Setup creates a private Python environment and records the SDK path for
`pumita.cmd`. Pass `-Python PATH` if you have no `py -3.12` launcher.
An offline kit includes the `dependencies` folder. Other builds need
network access for Python wheels or `-Wheelhouse PATH` pointing to the ten
wheels in `pumita-chat-win.lock`. Neither path requires a compiler.
This step installs no weights. The model list reports registration and file
size. `present_unverified` and `hash_verified: false` are normal when the file
is present with the expected size. The integrity
check below verifies its bytes. A later `models` call still reports its own
size-only check, even after verification.

## I want to quantize experts

```powershell
./pumita.cmd example demo --dataset captures
./pumita.cmd inspect demo
./pumita.cmd calibrate demo --dataset captures --output stats.json
./pumita.cmd plan stats.json --bpw 2.75
./pumita.cmd quantize demo --dataset captures --calibration stats.json --bpw 2.75 --encoder-dir encoders --output demo-out
./pumita.cmd verify demo-out
```

The example uses routed synthetic activations and eight experts. The final
check should return `verified: true` and eight experts. Reuse the same arguments
to resume an interrupted job. Use a fresh output directory for a new plan.
This example runs on HIP without a server or a model download.

## I want to chat

Choose [one pack](pumita-models.md) and leave space for the kit, logs and temporary files.
The example below selects the higher precision pack. Substitute `qwen4:2.25`
for the smaller download. The terminal shows progress as data arrives and
announces the SHA-256 check. If the transfer stops or you press Ctrl+C,
keep the partial file and repeat the same install command to resume.
The aliases `2.25` and `2.75` still work. The current conversation profile
uses 1,024 positions. Longer contexts are pending validation.

```powershell
./pumita.cmd install qwen4:2.75
./pumita.cmd verify --mode integrity
./pumita.cmd verify --mode load
./pumita.cmd verify
./pumita.cmd chat
```

Already have the model? Replace the install command with
`./pumita.cmd install qwen4:2.75 --offline --file 'D:\Models\Qwen4-H64-Mixed-3x275.basalt'`.
Original filenames work. The file stays in place. The kit uses the verified
AMD HIP runtime from your SDK beside the engine. A conflicting DLL causes a failure.

Integrity checks length and SHA-256 without requiring a GPU. Load starts
the engine, checks the selected format, residency and runtime, then shuts down.
Bare `verify` runs the five-request greedy regression. Each mode rechecks the
file. Use `--pack qwen4:2.25` to override the active pack for one command.
`./pumita.cmd benchmark` records startup and per-request timing including
first token and response time. It excludes warm-up from decode throughput.

After setup only **`./pumita.cmd chat`** is needed. Keep that PowerShell window
open while the model loads and while chatting. The local web interface opens
at http://127.0.0.1:8080/. On the initial console page, click **Chat** to
open the conversation. If an old browser tab is disconnected, use the URL and
tab for the currently running server, then open Chat there.

If port 8080 is occupied, choose a free port such as 8083.

```powershell
./pumita.cmd chat --port 8083
```

Use http://127.0.0.1:8083/ for that session. Press Ctrl+C in the server's
PowerShell window to stop it. Use `./pumita.cmd serve --port 8081` for the
HTTP API without a browser. The [API guide](pumita-api.md) also shows how to
change its port. Start the server through `pumita.cmd`. It supplies the SDK,
reader and state paths that `caldera/bin/basalt.exe` needs.

Use `./pumita.cmd models` to list registered files or
`./pumita.cmd install 2.25` to add and select another pack.

## After a restart

Open a terminal in the same kit folder. Run `./pumita.cmd models` to check
the selected file and `./pumita.cmd chat` to start the server again.
Send a new message and ask a follow-up that depends on the first answer.
A registered model remains selected. Conversation history depends on the client.
For a second, scripted conversation, stop chat and run the [API example](pumita-api.md).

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
origin or quality. Local packs support `verify --mode integrity` and
`verify --mode load`. Regression and benchmark require an official pack. Use `verify ARCHIVE_DIRECTORY` for the raw expert archive.

## If something goes wrong

- Run `./pumita.cmd doctor` to see the SDK, GPU bus and available disk space.
  If multiple supported cards are listed, pass `--device N` to the launch command.
- The model is hashed before launch. A large file on a slow disk may take time.
  An interrupted download resumes from its partial file if the server supports
  range requests. Check the file path in the error before moving a bad partial.
- A parity failure is a failed regression. Save the evidence path printed by
  `verify`. Do not replace its logs. The command checks five fixed requests.
  This does not establish logit equality or benchmark quality.
- The launcher keeps downloads, evidence and registration in `.pumita` inside
  the kit. **Back up this folder before removing the kit.** Files registered
  with `--file` remain at their original paths. To use a separate location,
  set `PUMITA_HOME` consistently before setup and in every new shell.
  The standalone wheel defaults to `$HOME/.pumita`. For a relocated kit,
  extract into a fresh folder, run setup and register the existing files again.
