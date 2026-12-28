# Independent matrix batches on HIP

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

The experimental tiled backend processes up to 32 equally shaped matrices
in one set of kernel launches. Each matrix has its own FP64 second moment,
damping, Cholesky factor, feedback and Trellis paths. GPU workgroups can
process different matrices concurrently while each matrix retains the LDLQ
block order. The hipSOLVER backend still handles one matrix at a time.

~~~python
from hip_encoder import HipEncoder

# grams [B, N, N], weights [B, R, N], sample_counts [B]
with HipEncoder(dll, N, R, table, batch_size=B) as encoder:
    encoder.prepare_batch(grams, samples=sample_counts)
    packed = encoder.encode_batch(weights)  # uint8 [B, R, 18 * (N // 64)]
~~~

Group inputs by shape. Use a smaller workspace for the last incomplete
batch. Use a single Gram for stacked gate and up rows only when both
projections share calibration inputs. A failed preparation invalidates the
whole batch. Prepare it again before encoding.

## SmolLM2-135M-Instruct on RX 9070 XT

[Raw timings, revision and hashes](../../results/trellis-amd/smol-hip-batch.json)
cover 24 paired rounds per size on Windows with HIP 6.4. The comparison
alternates execution order after one warmup per arm. Each group uses
one dense layer's BF16 gate and up projections stacked into 3072 by 576,
plus down at 576 by 1536. Both arms use the same stacking and factors.
Each size uses a prefix of the recorded layer list. Compare within rows.

| Groups | Serial median ms | Batch median ms | Speedup | Batch buffers MiB |
|---:|---:|---:|---:|---:|
| 2 | 38.16 | 29.00 | 1.32x | 148 |
| 4 | 78.80 | 50.88 | 1.55x | 296 |
| 8 | 157.37 | 89.10 | 1.77x | 592 |
| 16 | 310.62 | 162.76 | 1.91x | 1183 |

Time includes validation, transfers, factorization, encoding and output
readback. It excludes loading, stacking, Gram construction, workspace
creation and result checks. Memory estimates sum explicit device buffers
for both widths, excluding the serial control, driver and host allocations.
These are allocation sizes, not measured peak VRAM.

Every batch beat serial in all 24 pairs at each size. All packed bytes
matched serial in every round. A separate replay of the previous serial
DLL matched all 48 projection hashes. The 12 projections with historical
resident GPU results also matched. See [earlier discrepancies](CHOLESKY.md)
for the separate host comparison.

Each Gram uses 1,024 synthetic Gaussian rows with the default fixed damping
ratio of 0.05. Separate tests exercise unequal sample counts. SmolLM2 is
dense. These groups simulate independent expert workloads without routing,
model inference or quality measurements. Larger expert shapes require
their own memory and throughput measurements.

## Ember-2B first routed block

[Raw Ember results](../../results/trellis-amd/ember-hip-batch.json) use
all 32 FP32 routed experts of block 1. The capture stops at the FFN input.
It recomputes routes and post-SwiGLU moments on 262,144 calibration tokens
with four assignments per token. The reconstructed stats0.npz matched
the historical SHA-256, including the sampled routes and both moment tensors.
Counts range from 26,760 to 37,962. Each moment uses its own count for
normalization and the historical fixed 5% ridge for factorization.
The shared expert and later blocks are excluded.

Each cell is the median wall time in ms for **all 32 experts** on the
RX 9070 XT. Both projections use separate timing loops. Gate and up
share a factor within each expert. The benchmark rotates and reverses the
order over 20 rounds after warmup. Timing includes preparation from normalized
Grams, host transfers, encoding and readback. It excludes routing, moment
construction, normalization, stacking, workspace allocation and checking.

| HIP batch | Gate + up | Down |
|---:|---:|---:|
| 1 | 289.11 | 116.78 |
| 4 | 158.92 | 53.45 |
| 8 | 148.25 | 45.14 |
| 16 | 138.45 | 39.02 |
| 32 | 134.87 | 36.59 |

Batch 32 beat 16 in 19/20 and 20/20 rounds respectively. The two
workspaces require about 923 and 307 MiB of explicit device buffers at
32, roughly half at 16. The harness keeps multiple controls allocated.
These estimates exclude driver allocations and do not measure peak usage.
The earlier exploratory run had gate + up slightly faster at 16
(138.94 vs 139.37 ms). Prefer 16 when memory is tight.

All timed HIP outputs matched serial HIP byte for byte. Of 786,432 blocks,
47 differed from the archived candidates (25 scale only, 22 scale and codes).
Current host-feedback Vulkan reproduced the archive exactly. Resident
Vulkan differed from HIP in five blocks, all with changed codes and scales.
The cause and impact on model quality remain unknown. No full model was run.

## Replay

Follow the [environment setup](README.md#reproduction), then run

~~~powershell
cmake --build $out --target trellis_tiled
$tile = "$out/trellis_tiled.dll"
python -B "$src/check_batch.py" $tile
python -B "$src/compare_batch.py" $tile --rounds 24
~~~

For Ember, use separate processes for PyTorch ROCm and the HIP SDK. The
capture needs the pinned local Ember checkpoint, source, fit windows and
historical ldlq01/fit.json used by tests/reference/ember_eval.py. The replay
also checks ldlq01/candidates/0.npz against candidates/plan.json.
Choose an unused path for the capture. Use the same device as the HIP run.

~~~powershell
$cache = "$out/ember1.npz"
$env:PYTHONPATH = '.;tests/reference'
python -B "$src/ember_prefix.py" $cache
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
python -B "$src/compare_ember.py" $tile $cache --vk $vk --rounds 20
~~~
