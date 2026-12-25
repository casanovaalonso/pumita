# Serve the official Qwen4 H64 pack with a local Caldera build

Run from the Quantizame Esta root with Python 3.11 or later. Set the paths
to your Caldera executable, official H64 pack and HIP 6 SDK binaries.
Use the SHA256 recorded when you built the executable. Follow the
[Windows guide](QWEN_H64_WINDOWS.md) to place the matching SDK copy of
`amdhip64_6.dll` next to it. Windows can resolve the system DLL before
searching PATH. The smoke check requires the validated runtime 60450.10.

```powershell
$engine = 'C:\Caldera\build\basalt.exe'
$engineHash = '<64 hexadecimal digits from the build>'
$model = 'D:\models\Qwen4-35B-A3B-Trellis-H64.basalt'
$hip = 'C:\Program Files\AMD\ROCm\6.4\bin'
$launch = @(
    '--local', '--engine', $engine, '--engine-sha256', $engineHash,
    '--model', $model, '--profile', 'results/qwen4-caldera/h64-frequency.prof',
    '--hip-bin', $hip, '--hip-visible-devices', '1', '--gpu', '0'
)
python -B experiments/trellis_hip/serve_qwen_h64.py @launch --check-only
```

The check reads the entire 25,322,475,195-byte pack and verifies its SHA256
and the frequency profile against the launcher pins. It checks the engine
against your digest and looks for `amdhip64_6.dll` and `hipblaslt.dll` in
the SDK directory. It exits before starting Caldera or opening a GPU.
The launcher rejects adjacent copies of these two DLLs if their hashes
differ from those in the selected directory. This is not a trace of loaded
modules. Record actual loaded modules when validating a deployment.

To start the stdio server, run the same command without `--check-only`.
Every local launch repeats the checks. Caldera runs from the executable
directory unless you pass `--cwd` with another directory. The launcher
prepends the SDK directory to the child process PATH.

The example exposes physical HIP device 1 as logical device 0. With
`--hip-visible-devices 3,1 --gpu 1`, Caldera selects physical device 1.
Choose the indices for your machine.

Omitting `--local` and its options selects the historical pinned setup.
That mode supports `--control` for the shipped A profile and `--verify-model`
for a full pack hash. In both modes `--check-only` includes the full hash.


## Five-request regression

```powershell
python -B experiments/trellis_hip/serve_qwen_h64.py @launch --smoke D:\checks\frequency-01
```

Use a new directory each time. This test expects the RX 9070 XT, 10,240
resident experts, one-token windows and no prompt reuse. It records both
streams, the engine digest, command line and pass/fail status. It checks the
64-token warm-up and four 512-token greedy responses against independent
reference IDs. The 300-second timeout applies to the server process.
A changed digest, a protocol error or a wholly zero generation invalidates
the result. A single zero is legal. No failed request is retried.
A match does not imply equal logits or demonstrate a speedup.

The [fixture](qwen_h64_smoke.json) freezes the first five requests from
the affected process, in execution order. Each digest covers the generated
IDs as contiguous signed little-endian 32-bit integers. The source inputs
and consensus references are identified by their SHA-256 digests
`3e37978c499278602e8c1b74cc5b4ef8e3d88603fbdb87324bebb673f449ebc0`
and `c3250f6625c9059d5760ada3c6c65b175672fef5e04cc89513855ea8f609ec2a`.
See [the incident](QWEN_H64_INCIDENT.md) for the five prompt names.
To check the control arm, add `--control` and change `--profile` to
Caldera's `data/profiles/qwen4exp-40x256.prof`. Both profile digests are
pinned. Use a separate output directory for each arm.
