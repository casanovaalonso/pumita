# Ember feedback order and curvature preparation

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

These are block 1 calibration measurements on the RX 9070 XT, Windows,
HIP SDK 6.4. They cover 32 routed experts, 96 projection matrices and
786,432 packed blocks. No inference or held-out evaluation was performed.

## Reconstructing the 47 historical differences

The [controlled replay](../../results/trellis-amd/ember-feedback.json)
keeps weights, expert counts, calibration moments, ridge and codebook fixed.
The host uses single-threaded NumPy with OpenBLAS 0.3.30. The columns count
blocks differing from the historical archive.

| Feedback and RMS | Gate + up | Down |
|---|---:|---:|
| Host, original Vulkan | 0 | 0 |
| Host, rounded Vulkan | 0 | 1 |
| HIP, two 256-term sums, rounded | 0 | 1 |
| HIP, one 512-term sum, rounded | 46 | 1 |

For 1024 input columns the last 512 contribute to the first panel.
The default HIP kernel uses one running FP32 FMA sum. Splitting it
into two independently accumulated halves and adding the partials
reproduces the observed host order on Ember. This diagnostic is specific
to the workload and BLAS implementation. The 46 differences all occur
in groups 0 through 7. Of those, 25 change only scale and 21 change codes.
The remaining down block has no outer panel. It is the previously traced
[RMS difference](EMBER.md) in expert 10, row 561.

HIP had lower calibration MSE in 17 of the 26 affected rows and higher
MSE in nine. Among the 25 gate/up rows, the sum of row MSE multiplied by
routed count was 2511.93 for HIP and 2505.37 for the archive. For the down
row it was 501.54 and 526.66 respectively. These projections have different
scales and are reported separately. Neither picking winners on calibration
data nor changing the default order is justified by these local results.
The split is a diagnostic build option.

## Moving normalization to HIP

Use the original FP32 sums of outer products, before normalization.
The API requires one positive uint32 count per matrix. It uses the same
fixed 5% ridge as the historical Ember recipe. Counts normalize sums only.
For already normalized FP64 inputs or adaptive ridge use prepare_batch.

~~~python
with HipEncoder(dll, width, rows, table, batch_size=32) as worker:
    worker.prepare_moments(raw_sums, counts)
    packed = worker.encode_batch(weights)
~~~

The upload reuses rotation scratch. A tiled kernel reads both orientations,
divides each entry separately in FP64, then averages. The skew check compares
the squared Frobenius norms using a reduction with tolerance 1e-5 on the
norms. Reduction rounding can differ from NumPy at the validation boundary.
Nonfinite or invalid inputs reject the batch. The first rotation transposes
eight rows together for width 1024. In an exploratory 40-pair trial this
reduced preparation from 52.70 to 51.89 ms. At width 512 it went from
12.15 to 12.32 ms, so that width keeps the original layout.

[Raw timings, capture hash and output hashes](../../results/trellis-amd/ember-moments.json)
use 18 repetitions per arm, cycling through all six permutations three
times. Values are median ms for preparation only, including the blocking
transfer and factorization. The previous DLL is the rounded HIP build.

| Inputs and processing | Gate + up | Down |
|---|---:|---:|
| FP32 sums, NumPy normalization and validation, previous HIP | 706.79 | 154.37 |
| Precomputed FP64 Gram, previous HIP | 64.42 | 15.79 |
| FP32 sums, HIP normalization and validation | 58.38 | 14.33 |

The first row includes NumPy temporaries and norm computations. The
second gives the old path normalized input at no cost. Even against that
control, the device path was faster in 18/18 and 17/18 rounds. Total
preparation plus encoding fell from 135.78 to 128.74 ms and from 33.30
to 32.32 ms. Loading, moment collection, setup and result checks are excluded.
The combined moment payload fell from 320 to 160 MiB. All 64 FP64 lower
factors matched the previous DLL exactly, as did every packed output.
The result applies to this experimental API and this checkpoint.

## Reference implementations and next tests

* [Caldera's Qwen4 statistics](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/qwen4_expert_stats.py#L114-L141)
  use FP32 covariance sums. Its [NVFP4 recipe](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/docs/precision/calibrated-nvfp4.md#L15-L20)
  shares input correlations across experts and rescales by expert variances.
  That approximation changes the objective. Ember retains full per-expert
  moments. The [GPTQ converter](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/nvfp4_gptq_cuda.py#L80-L130)
  and [Basalt's copy](https://github.com/jesdga95/basalt/blob/98e671a33ec11594f7ee8313ac5c8b8bceadb18a/tools/convert/nvfp4_gptq_cuda.py#L80-L130)
  share Git blob 39415e0d255f2fd17508ae8150af05d4406093e4. They defer
  updates outside 128-column blocks to batched matrix products. Their
  [STQ packer](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/stq_pack.py#L1-L16)
  packages existing codes.
* [Basalt PDL](https://github.com/jesdga95/basalt/blob/98e671a33ec11594f7ee8313ac5c8b8bceadb18a/include/basalt/kernels/pdl.hpp#L1-L20)
  overlaps launch and constant reads. [Caldera disables PDL for HIP](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/include/basalt/kernels/pdl.hpp#L9-L25).
  Test HIP streams and events for independent experts with two bounded
  buffers. [Basalt's CUDA MXFP8 pipeline](https://github.com/jesdga95/basalt/blob/98e671a33ec11594f7ee8313ac5c8b8bceadb18a/src/kernels/cuda/native_mmvq_mx_cpasync.cuh#L30-L50)
  stages aligned 16-byte reads. Its staging strategy may transfer to HIP.
  Neither example measures LDLQ performance.
* Experimental ideas for this implementation include issuing only the
  lower-triangular Cholesky update tiles and passing device-resident moments
  directly from collection with explicit stream ownership. Require the same
  factor and packed-byte checks before adoption.

## Replay

Use the [Ember capture and builds](EMBER.md#replay) and the original
Vulkan build in $vk. Set $previous to the saved pre-optimization tiled DLL
for historical timing. Omitting --previous compares both APIs on the new DLL.

~~~powershell
cmake -S $src -B $out -G Ninja -DTRELLIS_PANEL_256=OFF
cmake --build $out --target trellis_tiled
$tile = "$out/trellis_tiled.dll"
$split = 'build/trellis-hip/split256'
cmake -S $src -B $split -G Ninja -DTRELLIS_PANEL_256=ON
cmake --build $split --target trellis_tiled
python -B "$src/feedback_ember.py" $cache build/ember-2b/ldlq01 $tile "$split/trellis_tiled.dll" "$rounded/nano_vulkan.dll" $vk
python -B "$src/check_moments.py" $tile
python -B "$src/compare_moments.py" $tile $cache --previous $previous
~~~
