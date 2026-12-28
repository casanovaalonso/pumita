# Reproducing the Pumita checks

The CPU, GPU and full-model checks answer different questions. Run the steps
in order and keep the first failure. Do not retry a parity mismatch to
produce a passing result. Use trusted code for any native execution.

## Public CPU jobs

The Pumita workflow builds a wheel, creates an isolated environment, copies
only NumPy and its native libraries from the build environment, installs the
wheel without a network dependency resolver and runs tests away from the
checkout. It checks imports, CLI entry points, the packaged H64 table and
both fixed ID panels. The dedicated Caldera job tests its converter, invalid
inputs, old formats and packaging. Both new workflows use standard public
Windows runners. They do not upload artifacts, download weights or dispatch
to a private machine.

To repeat Pumita's Windows CPU job from its root using Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: --require-hashes -r requirements/pumita-build-win.lock
python -I scripts/pumita_docs.py
python -I scripts/check_pumita.py
```

The general library tests use synthetic weights. Device tests are opt-in.
A model geometry test only checks planning and byte accounting until HIP
encoding is enabled. No public CPU job certifies GPU performance or parity.

## Trusted pair on an RX 9070 XT

Start from two clean checkouts. Build both projects using the
[native guide](pumita-build.md). Use an x64 developer PowerShell with CTest,
the same HIP SDK and its bin directory on PATH. The example uses the default
`build` output and a sibling Caldera checkout.

```powershell
python -m pip install --no-deps --no-build-isolation .
python scripts/check_pumita_pair.py --caldera ../caldera --build build --gpu 0 --out build/check-01
```

Select the physical device from `pumita doctor`. Omit `--gpu 0` for CPU
validation of a native build. Check `result.json` for both Git revisions,
dirty flags, engine identity, GPU selection and each test result. A dirty
tree is usable during development but cannot identify release sources by
commit alone. Every run needs a fresh output directory.

The paired check requires the selected HIP build, AUTO mode 4, five named
CTest checks and the companion converter. It validates hashes and checks that
the subprocess export actually ran. With a device it also requires HIP
round-trips, repeatability, representative expert projections at four
geometries, GDN rounding and the reader's parity and grouped kernels.
Each geometry exercises one expert on-device, not a complete new checkpoint.
The eight-expert [example](pumita-quickstart.md) covers the full file pipeline.

To check the historical allocation independently, use the layer receipt
directory from the BF16 teacher and the original model files:

```powershell
python scripts/check_pumita_layout.py --caldera ../caldera --captures RUN/capture --uniform MODEL225 --mixed MODEL275
```

This compares all router hashes, serialized expert layouts and section
lengths. It does not re-encode weights. The verified historical capture data
needed for a full re-encode is described in the [adapter guide](pumita-qwen4.md).

## Installed models and distribution

Register the matching packs as described in [first run](pumita-windows.md).
Run each with the Python environment that contains Pumita and the server
dependencies. Preserve the evidence path printed by each check.

```powershell
pumita verify --pack 2.25
pumita verify --pack 2.75
python scripts/check_pumita_http.py --pack 2.25 --out build/http-225
python scripts/check_pumita_http.py --pack 2.75 --out build/http-275
```

Each verification compares a warm-up and four greedy responses to the pinned
SHA-256 digests of the integer IDs. It checks the protocol, selected format,
resident experts, runtime and exit status. Equal IDs do not imply equal
logits. The HTTP check launches the installed CLI on a temporary loopback
port, checks the UI and one chat completion, then runs the [two-turn
client](pumita-api.md) with history and streaming. It saves the output as
`chat-example.log` and closes the process tree it started. `pumita benchmark` times the same regression after
excluding warm-up. It is a diagnostic, not a paired speed comparison.

To build a local Windows kit after validating a native build:

```powershell
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
python scripts/bundle_pumita.py --wheel dist/pumita-1.0.0a2-py3-none-any.whl --build build --out dist/pumita-1.0.0a2-win-x64.zip
```

The kit excludes model weights and AMD runtime libraries. For an offline
build, obtain the locked wheels in an empty folder on Windows x64 CPython
3.12, then include them in a second ZIP. Run the HIP check with no other
GPU workloads. Use a fresh output directory outside both repositories.

```powershell
python -m pip download --only-binary=:all: --require-hashes -r requirements/pumita-chat-win.lock -d wheels
$zip = 'dist/pumita-1.0.0a2-win-x64-offline.zip'
python scripts/bundle_pumita.py --wheel dist/pumita-1.0.0a2-py3-none-any.whl --build build --wheelhouse wheels --out $zip
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
python -I scripts/check_pumita_kit.py --kit $zip --sha256 $hash --sdk $env:HIP_PATH --out ../pumita-kit-check
```

This exercises two offline installs, repeated setup, missing-pack diagnostics,
the eight-expert example, resume and identical verified manifests. It does
not exercise Qwen generation, streaming, HTTP requests or an OS restart.
Preserve the ZIP digest and both install logs with the release evidence.

## Offline ZIP checks without a GPU

For a trusted offline ZIP, replace `--sdk $env:HIP_PATH` in the kit check
above with `--cpu-only` and use a new output directory. This mode checks
the manifest, installs the included wheels into two independent environments,
runs the planner and sends the two-turn example to the packaged server with
scripted answers. It needs loopback access. The result records `mock_engine`,
`model_loaded` and `setup_script`. It skips PowerShell setup, the SDK probe,
the launcher and GPU execution. Keep this evidence separate from the HIP run.

## Check the distribution guides

Run `python -I scripts/pumita_docs.py --kit PATH_TO_ZIP` in the build
environment. The checker resolves local Markdown file links, checks sections
in the product guides, parses direct Pumita command lines and checks the
compatibility block against the versioned catalog. It works offline. Check
external destinations separately before publication.

Use `python -I scripts/pumita_docs.py --matrix` for the block between the
catalog markers in [the model guide](pumita-models.md) and each Hugging Face
model card. Stage the two README files under `CARDS/<model-repository-name>/`,
using the model file name without `.basalt` for the repository directory. Check
both with `python -I scripts/pumita_docs.py --cards CARDS`. The checker requires
the shared block, complete file size and revision-pinned download link. Compare
the staged and published cards before tagging. These commands work locally.

The installed wheel check runs the four documented CPU planner commands
against synthetic data and checks the byte budget. The hardware kit check
requires the SDK and an exclusive Radeon. Parsing an argument list does
not execute hardware, download a model or test another shell. Keep actual
setup, registration, generation, streaming and restart logs separately.
