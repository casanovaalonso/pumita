# Uniform H64 regression and token protocol

For **chat with text**, follow the [server guide](../../docs/qwen4-mtp.md).
This page describes the low-level `--serve` token protocol for the original
uniform H64 pack. The launcher's size and digest checks require the
original files at the model repository roots. The rebuilt files under
`mtp/` have different digests.
For [D275](QWEN_D275.md) use `--pack d275 --control` with its own fixture
and the shipped control profile. The same HIP 7.2.1 executable reads both packs.

Run `--local` from the Pumita root with
Python 3.12. Set the paths to your Caldera executable, official
H64 pack and HIP 7.2.1 SDK binaries.
Use the SHA256 recorded when you built the executable. Follow the
[Windows guide](QWEN_H64_WINDOWS.md) to place the matching SDK copy of
`amdhip64_7.dll` next to it. Windows can resolve the system DLL before
searching PATH. Use the same SDK for the build and the launch.

```powershell
$engine = 'C:\Caldera\bin\basalt.exe'
$engineHash = '<64 hexadecimal digits from the build>'
$model = 'D:\models\Qwen4-35B-A3B-Pumita-2.25bpw.basalt'
$hip = 'C:\ROCm\py721\_rocm_sdk_devel\bin'
$launch = @(
    '--local', '--engine', $engine, '--engine-sha256', $engineHash,
    '--model', $model, '--profile', 'results/qwen4-caldera/h64-frequency.prof',
    '--hip-bin', $hip, '--hip-visible-devices', '0', '--gpu', '0'
)
python -B experiments/trellis_hip/serve_qwen_h64.py @launch --check-only
```

The check reads the entire 25,322,475,195-byte pack and verifies its SHA256
and the frequency profile against the launcher pins. It checks the engine
against your digest and reads the major and minor version from
`include/hip/hip_version.h` under the SDK root. It requires the pinned HIP 7.2.1 build and
nonempty `amdhip64_7.dll` and `libhipblaslt.dll` in the SDK bin directory.
The check exits before starting Caldera or opening a GPU.
The adjacent HIP DLL must match the SDK copy byte for byte. If the engine
directory also contains `libhipblaslt.dll`, its hash must match too.

To start the stdio server, run the same command without `--check-only`.
Every local launch repeats the checks. Caldera runs from the executable
directory unless you pass `--cwd` with another directory. The launcher
prepends the SDK directory to the child process PATH.

The example exposes physical HIP device 0 as logical device 0. With
`--hip-visible-devices 3,1 --gpu 1`, Caldera selects physical device 1.
Choose the indices for your machine.

The launcher checks the pinned HIP runtime, hipBLASLt and COMGR from
the 7.2.1 Windows lock. Historical 6.4 tooling remains in the project
history at revision b04361f. The frozen test vectors are unchanged.

## Five-request regression

The reference IDs are frozen from HIP 6.4. Earlier HIP 7.2.1 builds
could produce token 22561 instead of 2321 at zero-based warm-up step
11. Both profiles agreed with each other even when the fixture failed.
Use a build with the recurrent normalization rounding fix and run
the GPU rounding test, the five requests and the [fixed-prefix
comparison](QWEN_H64_WINDOWS.md#fixed-prefix-check-across-profiles).
Keep the original digests and preserve failed logs.

```powershell
python -B experiments/trellis_hip/serve_qwen_h64.py @launch --smoke D:\checks\frequency-01
```

To locate the first differing token, optionally append
`--historical-stdout <path>` pointing to an archived server.out or its
directory. The launcher checks all five archived sequences against
the fixture before using them for diagnostics. A failed result records
the observed and expected counts, digests and whether all IDs were zero.
Without authenticated IDs a digest cannot identify the differing token.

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
