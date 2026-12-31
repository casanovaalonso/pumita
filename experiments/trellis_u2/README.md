# Trellis U2 for Qwen4 35B

This branch contains three separate experiments. The first converts all
10,240 routed experts in Pumita 2.25. The second replaces only the 256
routed MTP experts for a 2.25 or 2.75 H64 model. The third studies how
to assign mixed precision under fixed quotas for 2.75.

Use the [experimental Caldera reader](https://github.com/casanovaalonso/caldera/tree/experiment/trellis-u2).
The [published packs](../../docs/qwen4-mtp.md) still use H64. This branch
contains source code and measurement records. It ships no U2 weights.

## Replay the measurements

Run from the root of Pumita with Python 3.12 and NumPy. The first command
needs no GPU, model, compiler or network.

~~~bat
python experiments\trellis_u2\replay.py
~~~

The script recomputes rates, scores and perplexity from the
[measurement records](../../results/trellis-u2), checks token hashes
within each model, and replays the sensitivity assignments. It checks
the recorded residuals and FP64 recoveries. It does not rerun inference,
execute generated code or recompute Gram matrices.

### Full 2.25 model

Windows, RX 9070 XT 16 GiB, HIP 7.2.1, PyTorch 2.9.1. The experiments
used [Pumita 887c464](https://github.com/casanovaalonso/pumita/commit/887c4640609a8672e1e6ba4ad071ae53c5e071ff)
and separate reader patches on [Caldera dadebf8](https://github.com/casanovaalonso/caldera/commit/dadebf8f428ba0d88175a63fa46690981017ae3a).
The combined branch has newer prefill support and reorganized drivers.
These historical timings do not measure that combined build.

| Measure | A, H64 | B, U2 |
| --- | ---: | ---: |
| Complete pack bytes | 25,322,475,969 | 25,322,475,969 |
| Perplexity | 4.63744 | 4.64452 |
| HumanEval pass@1 | 139/164 | 144/164 |
| Plain tokens/s | 116.77 | 122.21 |
| MTP tokens/s | 240.25 | 223.49 |
| DFlash2 tokens/s | 280.58 | 249.46 |

The comparison keeps attention, dense weights and draft weights fixed.
The five Qwen4-HIP prompts ran in ABBA order for each mode, in fresh
processes. Rates average the two runs per arm. Each rate measures visible
tokens after the first divided by elapsed streaming time. The plain gain
did not carry over to HumanEval. The two speculative modes matched their
own model's greedy tokens. HumanEval used one greedy completion per task,
a 512-token cap and isolated CPython tests under WASI. The paired 95%
interval for the score difference spans −1.83 to +8.54 percentage points.

Perplexity covers 32 paired 256-token windows, indices 1664–1695, with
127 next-token predictions per window. The relative change was +0.15%
with a 95% interval from −1.62% to +2.00%. An interrupted U2 capture
ran out of disk space. Its written prefix matched the complete rerun,
which supplies the reported data. Neither quality difference is conclusive.

### U2 draft only

On the separate 25-prompt panel, the 2.25 H64 model averaged 191.07
tokens/s with the calibrated H64 draft and 196.57 with U2. Acceptance
rose from 64.42% to 65.51%. For 2.75 the rates were 164.96 and 169.17,
while acceptance fell from 67.16% to 66.36%. The 2.25 HumanEval run saved
only one verification window out of 3,437. See [panel data](../../results/trellis-u2/mtp-perf-rates.csv)
and [coding data](../../results/trellis-u2/mtp-human-rates.csv).

### Sensitivity

The sensitivity module fits on 256-token calibration windows. Each window
has equal total weight and each token's influence is capped at four times
the window median energy. The guarded variant freezes the original tier
for an expert with a single contribution above 1% of total routed energy.
Dynamic programming preserves 128 H64, 96 down-only Q4 and 32 all-Q4
experts per layer. Layers 3, 18 and 33 improved over the prior rule in
34/48 development windows, then 27/48 additional BF16 windows and only
24/48 against the published allocation. This is a local study. It does
not change the 2.75 distribution or the uniform U2 encoder.

## Build and run the experimental code

Use an x64 Visual Studio developer shell, an AVX2 CPU and the matching
Caldera checkout in a sibling directory. The CPU draft encoder uses
blocks.dll. The optional HIP build targets gfx1201 and also builds
vertical.dll and parity.dll. Set HIP_PATH to the HIP 7.2.1 SDK root with
rocBLAS and rocSOLVER and put its bin directory first on PATH. The GPU
commands require a matching ROCm build of PyTorch. Use one GPU.

~~~bat
experiments\trellis_u2\build.cmd ..\caldera
python experiments\trellis_u2\replay.py --native
~~~

Omit the Caldera argument for a CPU-only build. Run without Python
optimization so the numerical checks stay enabled. Use a fresh output
directory on each invocation.

### Full conversion

Supply the pinned Qwen4 BF16 shards, a locally verified inventory from
[the shard checker](../trellis_hip/qwen_bf16_shards.py) and the BF16
teacher captures required by [read_capture](../trellis_hip/qwen_bf16_encode.py).
Each capture contains the training activations, eight routed IDs per
token and its JSON record. The input paths below are examples. These
calibration inputs are not included. Test a single layer first.

~~~bat
python experiments\trellis_u2\encode.py trunk --source data\bf16 --inventory data\inventory.json --capture data\capture --layer 0 --out build\u2-layer
python experiments\trellis_u2\parity.py build\u2-layer\00-000.bin
~~~

Parity injects a silent inverse error in a small test, checks CPU FP64
recovery and compares the first 16 real experts with Caldera's HIP
prefill and grouped decoder. The encoder uses 15-bit circular states,
two bits per label, a local FP32 scale per 128 weights, a gain of 1.04
and a 128-point Walsh-Hadamard transform. It applies sequential GPTQ
feedback in activation order. In the full model the labels are repacked
into vertical eight-row groups. See the [type 226 layout](https://github.com/casanovaalonso/caldera/blob/experiment/trellis-u2/docs/model-file/trellis-u2.md).

The original 128-way FP32 Cholesky calls sometimes returned incorrect
results with no error flag. This encoder limits each solver call to 16
matrices. It checks every factor against the symmetric Gram matrix using
the maximum absolute entry of U G Uᵀ − I. A bad status, a nonfinite
residual or a residual over 0.003 triggers CPU FP64 recovery. The FP64
residual must be below 10⁻⁶ and the converted factor must pass the FP32
check again. The recorded conversion recovered 54 of 20,480 factors.
This workaround applies to this U2 experiment.

To assemble a complete model, use the [2.25 MTP control](../../docs/qwen4-mtp.md).
The encoder verifies its SHA-256 and writes a new file. Allow at least 35 GB
of additional storage for half-layers and the output pack, beyond the
source, captures and control file.

~~~bat
python experiments\trellis_u2\encode.py trunk --source data\bf16 --inventory data\inventory.json --capture data\capture --control weights\Pumita-2.25-official-MTP.basalt --out build\u2-full
~~~

### Draft bank

Supply the official BF16 MTP checkpoint accepted by the
[rebuild tool](../trellis_hip/qwen4_mtp_rebuild.py) and a calibration
trace from the H64 model. The CPU encoder uses row-major labels for the
draft bank. Its byte count matches the calibrated H64 bank, but the
formats are incompatible. Follow the [MTP reader instructions](https://github.com/casanovaalonso/caldera/blob/experiment/trellis-u2/docs/trellis-u2-mtp.md)
to select the bank and run parity.

~~~bat
python experiments\trellis_u2\encode.py mtp --source data\mtp --trace data\fit.rows --caldera ..\caldera --out build\draft
~~~
