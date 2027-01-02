# Qwen4 H64 on the RX 9070 XT

This path targets Windows x64, one gfx1201 card, HIP SDK 7.2.1 and Caldera.
The legacy GGUF and Vulkan experiments are independent of these commands.
Run commands from the Pumita root. Use an x64 Visual Studio
developer PowerShell with CMake and Ninja. Check the exit status after each
command and keep the build directories separate.

## CPU checks

Use a fresh CPython 3.12 x64 environment. The minimal suite runs with
NumPy only. It tests the pinned export verifier using synthetic files,
the encoder boundary, worker setup and the server protocol. It does not
run a model. The private source test skips if the original traces are
absent. The PyTorch PLE tests run separately in the teacher environment.

```powershell
python -I -m pip install --only-binary=:all: --require-hashes -r requirements/h64-cpu-win.lock
python -EBs -m unittest tests.test_qwen_bf16_corpus tests.test_qwen_bf16_encode tests.test_qwen_bf16_expert_error tests.test_qwen_bf16_metrics tests.test_qwen_caldera_pairs tests.test_qwen_bf16_pipeline tests.test_qwen_bf16_resume tests.test_qwen_bf16_shards tests.test_qwen_bf16_verify_banks tests.test_qwen_hip_sdk tests.test_qwen_moments_build tests.test_qwen_moment_parity tests.test_qwen_rocblas
python -EBs -m unittest discover -s tests -p 'test_qwen_h64*.py'
```

## Build Caldera

For a first installation, follow [the Windows walkthrough](../../docs/qwen4-amd-windows.md).
One dedicated [Caldera checkout](https://github.com/casanovaalonso/caldera/tree/34b974aca9b96f469eff3a380ab0b5b67aff9e55)
builds both uniform H64 and [D275](QWEN_D275.md). This revision includes
the HIP GDN rounding fix, the mixed v8 loader and automatic sizing for
packed prefill. Use HIP 7.2.1 for both packs.
A PyTorch installation alone is insufficient. Use the [AMD Windows 7.2.1 packages](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html)
for the reference development environment. The SDK lock covers the four AMD
packages only. It does not install PyTorch, a driver or a system-wide SDK.
The tested setup used AMD Clang 22, MSVC 14.50 and Ninja. Its HIP runtime
reports 70253211 and hipBLASLt reports 100202 (1.2.2, revision 98f923c854).
The incompatible 7.2.0.dev0 preview reported 70226024 and 100200. Keep their output trees
separate. Record the actual DLL hashes for each run.

The greedy fixture and the fixed-prefix score file have independent
historical digests. Both tests must pass before comparing performance.
See [the regression](QWEN_H64_SERVE.md#five-request-regression).

In a fresh CPython 3.12 x64 environment use the following commands.
The small rocm source archive requires setuptools to build. The pinned
AMD files are verified by pip. Use the same environment for initialization
and the path query. For an expanded SDK set HIP_PATH directly to its
root and skip the package and initialization steps. Use short paths.

```powershell
python -I -m pip install setuptools==80.10.1
python -I -m pip install --no-deps --no-build-isolation --require-hashes -r requirements/h64-rocm721-win.lock
python -B -m rocm_sdk init
$env:HIP_PATH = (python -B -m rocm_sdk path --root)
$env:PATH = "$env:HIP_PATH\bin;$env:HIP_PATH\lib\llvm\bin;$env:PATH"
$table = (Resolve-Path formats/trellis-h64-v1/levels.f32le).Path
$c = (Resolve-Path ../caldera).Path
$b = Join-Path $PWD build/caldera-h64-hip721
python -EBs experiments/trellis_hip/build_qwen_caldera.py --caldera $c --sdk $env:HIP_PATH --out $b --exact-prefill --d275-prefill
python -IB "$c/tools/convert/test_trellis_h64.py"
python -IB "$c/tests/kernels/test_h64_windows.py"
python -IB "$c/tests/kernels/test_h64_wmma.py" $table
```

The build script configures the 7.2.1 compiler, device libraries, HIP
platform and CMake search path in its child processes. It removes inherited
CFLAGS, CXXFLAGS, CPPFLAGS, LDFLAGS, CL, _CL_, LINK, _LINK_ and
CMAKE_TOOLCHAIN_FILE from those children while retaining the Visual Studio
INCLUDE, LIB and LIBPATH settings. Use a fresh build tree: CMake can retain
flags already cached by an earlier configure. It selects only
gfx1201 and Qwen4, checks imports, puts the matching `amdhip64_7.dll`
beside the test executables and the server, runs the CPU tests (including greedy ID validation) and
writes `h64-build.json` in the build tree. Windows may resolve a DLL from
System32 ahead of PATH. Use a fresh checkout and output tree when changing
SDKs. Keep the SDK installed for hipBLASLt and its device libraries.
Confirm `AUTO -> 4 for gfx1201` in the configure log.

The two prefill switches enable packed expert projections for 2.25 and
2.75 respectively. Pass both on every scripted rebuild. For a single
user on one card, omit `--prefill` or pass `--prefill auto` when serving.
The engine considers the context, free VRAM, expert cache and active
drafter at startup. Check `H64 prefill auto` for the chosen cap and
workspace reservation. See [Caldera's memory policy and parity checks](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/model-file/trellis-h64-prefill.md#automatic-block-size)
and [Radeon results](../../docs/qwen4-radeon.md).

The default Basalt executable is `bin/basalt.exe` under the Caldera source tree.
Use [the server guide](../../docs/qwen4-mtp.md) for DFlash2, MTP or
plain text generation. The [protocol launcher](QWEN_H64_SERVE.md)
checks the original packs against their frozen fixtures.
Record the executable and loaded runtime hashes for each build. For uniform H64 use
`--smoke` on both profiles before comparing performance. D275 uses the control profile.

## Generate the routed experts

For a local rebuild, use the [HIP encoder](QWEN_H64_BUILD.md) and
[BF16 pipeline](QWEN_BF16.md). Keep the original 33-shard snapshot,
its HF metadata and index, the teacher packages and
[exported corpus](QWEN_BF16_CORPUS.md) available offline. The expert
banks come directly from BF16. The published pack also needs a verified
STQ PAIR1 base for the sections outside the routed experts.

```powershell
$banks = 'D:\work\qwen4\banks'
$base = 'D:\models\Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt'
$pack = 'D:\models\reconstructed.basalt'
python -IBS experiments/trellis_hip/qwen_h64_contract.py --banks $banks --manifest-sha256 906c675cd7ddd375053c55fd24bd811e6d06dd7069d3de8ee9229e63177aeb4c
if ($LASTEXITCODE) { throw 'Official bank digest check failed' }
python -IB "$c/tools/convert/trellis_h64.py" --source $banks --check-layer 0
if ($LASTEXITCODE) { throw 'Caldera layer check failed' }
python -IB "$c/tools/convert/trellis_h64.py" --source $banks --base $base --out $pack
if ($LASTEXITCODE) { throw 'Packaging failed' }
Get-FileHash -Algorithm SHA256 $pack
```

The bank check uses only the standard library. The pinned digest above
identifies the exact original manifest bytes, including whitespace. For a
new export use its independently recorded digest. Omitting the pin checks
internal consistency only. The reader also checks scale bits and the
converter binds non-expert sections to the base header. Use a new output
directory when the verification code changes. Old verification receipts
cannot authorize reuse with a different implementation.

The official uniform pack has 25,322,475,195 bytes and SHA-256
`26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3`.
A different hash needs an investigation before using this regression.

## GPU validation

Choose the physical HIP index for your own machine. Confirm the GPU name
and PCI address in the logs. Reserve the card exclusively for measurements.
The following commands actually run GPU work. The real-layer test needs a single bank
fixture generated from the verified banks above. Passing a full model
to this particular test will fail the one-layer layout check.

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
& "$b/gdn_hip_rounding.exe"
if ($LASTEXITCODE) { throw 'GDN rounding check failed or device not supported' }
& "$b/trellis_h64_parity.exe" $table
& "$b/trellis_h64_grouped.exe"
$fixture = Join-Path $b layer0.basalt
python -EBs "$c/tools/convert/trellis_h64_fixture.py" --source $banks --layer 0 --out $fixture
& "$b/trellis_h64_grouped.exe" --real-layer $fixture
python -IB "$c/tools/convert/test_trellis_h64.py" --reader "$b/trellis_h64_grouped.exe"
```

The real-layer test compares intermediate and output activations and
checks the FP16 prefill weights. Its default inputs are unit vectors.
It does not replace a paired comparison against BF16 or a controlled
end-to-end benchmark.

## Fixed-prefix check across profiles

The evaluator applies a 600-second deadline separately to READY, each GEN
and QUIT. Adjust it with `--timeout-s`. A timeout stops the launched
child and fails the run without retry. After launch, inspect `engine.log`
and `run.json` for the failing phase, error and exit status. Only a
completed receipt with `passed=true` qualifies for comparison.
Optional `--generate` requires the tokenizers package (tested with
0.22.2). Set `H64_BF16_ROOT` to the model directory containing
`tokenizer-compat/tokenizer.json`. Its digest is checked before launch.
Fixed-prefix scoring alone requires neither dependency.


Use the H64 work directory containing the official pack, `gpu.lock` and
the verified `corpus/eval.i32`. Set H64_CALDERA to the checkout whose
`bin/basalt.exe` was built above. Confirm the adapter before assigning its
ordinal. Set `$results` to an unused directory outside the work tree.

```powershell
$env:H64_WORK = (Resolve-Path build/qwen4-bf16-full).Path
$env:H64_CALDERA = $c
$env:HIP_VISIBLE_DEVICES = '0'
python -EBs experiments/trellis_hip/qwen_caldera_eval.py --model h64 --profile "$c/data/profiles/qwen4exp-40x256.prof" --count 4 --max-context 1024 --historical-parity --out "$results/A"
if ($LASTEXITCODE) { throw 'Control scoring failed' }
python -EBs experiments/trellis_hip/qwen_caldera_eval.py --model h64 --profile results/qwen4-caldera/h64-frequency.prof --count 4 --max-context 1024 --historical-parity --out "$results/B"
if ($LASTEXITCODE) { throw 'Frequency scoring failed' }
if ((Get-FileHash "$results/A/rows.bin").Hash -ne (Get-FileHash "$results/B/rows.bin").Hash) { throw 'Different full scores' }
```

Check both run.json receipts for the same model, engine and SDK. Each
binary contains 508 positions from four development windows with all
248,320 vocabulary entries per position. With `--historical-parity`
each run must also match SHA-256
`6e6f16f842b9e6ae684bbb7910899b0526b5d360747c962e6f7ca9ecb888ba48`
from the archived HIP 6.4 control. This includes the position, target
and FP32 log probabilities. A mismatch retains the observed digest,
raw file and failed run receipt. The two commands above require full
residency and a 1,024-token context. Keep the separate greedy test.

For the extended HIP 6.4 control, reserve 8,073,477,376 bytes for scores.
This case uses windows 64–127 at context 512 with no EOS override.
It only accepts the control profile. The 8,128 positions must match
`c5c123d2a153ed2352119acea78ebaaf6db8ece9d315ca2f3c4916b407c1de43`.
These development windows also appear in quality comparisons.

```powershell
python -EBs experiments/trellis_hip/qwen_caldera_eval.py --model h64 --profile "$c/data/profiles/qwen4exp-40x256.prof" --start 64 --count 64 --max-context 512 --historical-parity --out "$results/extended-A"
if ($LASTEXITCODE) { throw 'Extended historical parity failed' }
```

The paired BF16 comparison requires a new 7.2.1 reference and accepts
H64_TEACHER_RUNTIME for the isolated teacher packages.

## Additional engineering checks

- [Verify historical banks with bounded disk usage](QWEN_BF16_VERIFY_BANKS.md)
- [Compare the hybrid CPU decoder builds](QWEN_H64_HYBRID.md)

## Small paired development probe

Use an isolated teacher environment as in the bank verification guide.
The inventory must match the BF16 snapshot. Set `$probe` to an existing
empty results directory, `$inventory` to the verified inventory file,
`$bf16` to the snapshot and `$env:H64_STQ_PACK` to the STQ3 pack.
Use the same H64_WORK, H64_CALDERA, device and stock profile as above.
Run one GPU job at a time. Here `$teacherPython` imports the isolated
ROCm 7.2.1 PyTorch packages. Use the evaluation environment for `python`.

```powershell
$tools = "experiments/trellis_hip"
& $teacherPython -Bs "$tools/qwen_bf16_reference.py" --root $bf16 --out "$probe/teacher" --inventory $inventory --corpus-export "$env:H64_WORK/corpus" --start 0 --count 4 --batch 4 --probe --rows "$probe/bf16.bin"
if ($LASTEXITCODE) { throw 'Reference failed' }
foreach ($model in 'h64','stq') {
    python -EBs "$tools/qwen_caldera_eval.py" --model $model --profile "$c/data/profiles/qwen4exp-40x256.prof" --count 4 --out "$probe/$model"
    if ($LASTEXITCODE) { throw "Scoring failed for $model" }
}
```

Run the paired CPU comparison from the same directory.

```powershell
python -EBs "$tools/qwen_bf16_metrics.py" --reference "$probe/bf16.bin" --h64 "$probe/h64" --stq "$probe/stq" --corpus "$env:H64_WORK/corpus/eval.i32" --out "$probe/metrics.json"
if ($LASTEXITCODE) { throw 'Comparison failed' }
```

This checks candidate receipts and complete log-probability rows. Record
the teacher's stage receipts and binary hash separately to establish
which reference was supplied. Keep the inputs immutable during scoring.
The report uses a paired bootstrap over windows with seed 9070 and
10,000 resamples. It reports KL and top-1 differences (H64 minus STQ)
and the H64/STQ perplexity ratio. A single window cannot estimate
between-window uncertainty. These intervals describe this input sample.
The probe limits the backbone inputs and uses separate stage receipts.
Batch shape can affect rounding. These reused windows are for diagnosis
and cannot serve as a held-out evaluation or complete reference.

## Resume a full development comparison with smaller temporary files

Use a dedicated H64_WORK with verified corpus, inventory, banks, packs
and the complete 7.2.1 reference (all 2,048 windows, batch 16). Set
H64_BF16_ROOT to the original BF16 snapshot, H64_TEACHER_RUNTIME to
the isolated teacher directory, H64_CALDERA to the built checkout,
H64_STQ_PACK to the STQ pack and HIP_PATH to the pinned SDK.
Use one device and one job. Do not mix the jobs above with this run.

```powershell
python -EBs "$tools/qwen_caldera_pairs.py" --chunk-size 4 --stop 4
if ($LASTEXITCODE) { throw 'First segment failed' }
python -EBs "$tools/qwen_caldera_pairs.py" --chunk-size 4 --stop 2048
```

Each window needs 127 × (12 + 4 × 248320) bytes per model. The disk
guard adds 12 GiB to three simultaneous score files. At four windows
the minimum is 13.41 GiB, compared with 34.56 GiB for 64. Smaller
segments require more engine launches. They leave the BF16 backbone
batch size and the scoring positions unchanged. Use a power of two
from 1 through 64 and a stop aligned to it. Each smaller size has a
separate checkpoint directory. A reader transition requires the original
64-window protocol. Keep each run on a fixed revision. A source change
can invalidate existing checkpoints even when the arithmetic is unchanged.

## Read every routed bank with the HIP kernel

After a completed replay, point `$banks` to the directory containing the
40 physical layer files and manifest.json. The replay's disposable output
has receipts, not physical copies. Use the Caldera checkout and build
directory from the same build. Set HIP_PATH and HIP_VISIBLE_DEVICES as
above. Run with exclusive GPU access in a new results directory.

```powershell
python -EBs experiments/trellis_hip/qwen_h64_readback.py --caldera $c --build $b --banks $banks --out "$results/readback"
if ($LASTEXITCODE) { throw 'Readback failed' }
```

The check uses one temporary fixture at a time. It compares all 256
experts per bank, checks decoded FP16 values and tests projections on
unit inputs. The grouped reader enforces its per-element tolerances.
Inspect run.json and the per-layer logs on failure. This does not test
the router, a representative distribution of activations, the quality of
the trained model or sustained generation.

## Diagnose expert error on the CPU

Use the verified source weights, inventory and bank directory from the
same build. The CPU check reads selected BF16 tensors and decodes each
routed H64 expert once per layer. No model server or GPU is required.
Start with a small deterministic pipeline check. Synthetic inputs do
not represent the model's activation distribution.

```powershell
$probe = 'experiments/trellis_hip/qwen_bf16_expert_error.py'
$common = @('--root', $sourceBF16, '--inventory', $inventory, '--banks', $banks)
python -EBs $probe @common --layers 0 19 39 --synthetic --experts 0 127 255 --rows 16 --out "$results/synthetic.json"
if ($LASTEXITCODE) { throw 'Expert check failed' }
```

Set `$sourceBF16` to the original BF16 model directory and `$inventory`
to its verified inventory JSON before constructing `$common`. Use a new
output file for each run. Two optional private input formats support
measurements on real activations.

- `--capture DIR --layers 0 1 2 --rows 512` reads the pinned two-window
  fit probe. Each layer has a JSON receipt, 512 × 2048 little-endian BF16
  values and 512 × 8 little-endian uint16 expert IDs. These calibration
  data have no mixture weights. A full calibration run has a different layout.
- `--trace DIR --layers (0..39) --rows 16` in PowerShell uses the first 16
  consecutive single-token decode snapshots sorted by position. Set
  `--trace-start 175` to require absolute position 175 as the first one.
  Each
  `dec-POS-01.bin` contains 40 layer records of three 2048-element FP32
  vectors, eight int32 IDs and eight FP32 routing weights, little-endian.
  The third vector is the expert input. The report hashes the supplied
  files. Check trace provenance separately. Use the same frozen routes
  for both branches and omit `--experts` in either replay mode.

The evaluator projects FP32 activations against BF16-source and H64
weights in FP32, accumulating error statistics in FP64. For each metric
`relative_l2` is the square root of total squared difference divided by
the square root of total squared reference norm. `output` compares full
individual expert outputs. `weighted_output` compares their weighted sum
when routing weights exist. `down_isolated` uses identical source hidden
activations on both sides. Each `restore_*` replaces one H64 projection
with the BF16 source and measures the residual output error. These
effects interact and cannot be summed. The `weighted_restore_*` metrics
apply the same substitutions before summing the routed outputs. They do not measure free routing,
a deployed mixed format or language quality.

For a byte-checked trial of higher precision in selected down matrices,
see the [fixed-route mixed probe](QWEN_H64_MIXED_PROBE.md).
For executable per-expert packs including gate and up, see the
[H64 mixed pack workflow](QWEN_H64_MIXED.md).
