# Ember block 1 precision check

[Paired timings and hashes](../../results/trellis-amd/ember-hip-rounded.json)
use the [same 32 routed experts and calibration](BATCH.md#ember-2b-first-routed-block)
as the earlier comparison. All 786,432 packed blocks match between the
previous HIP kernel, optimized HIP and the **opt-in** rounded Vulkan shader
on the RX 9070 XT. The public default shader is unchanged.

## What differed

The original resident Vulkan shader differed from HIP in two rows of
expert 10. Indices start at zero. Gate row 290 first diverged at group 3.
LDLQ propagates errors toward lower groups, which also changed groups
2, 1 and 0. Down row 561 differed only at group 0.

Replaying the two corrected 64-element inputs in an instrumented copy of
the original shader gave the following unsigned FP32 bit patterns. Both
winning trials used multiplier 1. The energy matched the host replay.

| Row | Energy | Vulkan RMS | Rounded RMS |
|---|---:|---:|---:|
| Gate 290 | 979029158 | 996977535 | 996977536 |
| Down 561 | 1049963483 | 1032465991 | 1032465992 |

Changing only HIP sqrtf to the native AMD square root reproduced the
original Vulkan output. That change increased the calibration error of
both affected rows. We kept sqrtf and added a Vulkan option that rounds
the square root using integer comparisons against squared midpoints.
An isolated shader probe matched NumPy FP32 sqrt on 65,543 inputs,
including zero, subnormals and the largest finite positive value.

| Row | Original resident Vulkan | HIP and rounded Vulkan |
|---|---:|---:|
| Gate 290 | 5.135701e-6 | 4.431129e-6 |
| Down 561 | 0.01562749 | 0.01488209 |

These are local estimates of mean squared output error for one linear
projection row, computed as eᵀGe with decoded weight error e and normalized
calibration moment G. The quadratic form uses FP64 and the original moments
were accumulated in FP32. This does not measure held-out accuracy, expert
output after routing, KL or perplexity. The archived host-feedback path
still differs in 47 blocks. The [feedback and curvature audit](CURVATURE.md)
isolates these differences and compares raw moment processing.

## HIP performance

The search now uses 128 threads per workgroup to share the 4,096 levels
across more rows. The first processed block bypasses feedback because
there are no preceding quantization errors. A separate pairwise minimum
reduction gave mixed timings and was dropped.

Median wall times in ms for 32 experts over 20 alternating pairs, excluding
warmup. Both HIP builds used identical inputs and a batch of 32. Encoding
includes weight upload and packed readback. Total also includes Gram
upload and factor preparation. Vulkan ran separately for correctness.

| Projection | Previous encode | New encode | Previous total | New total |
|---|---:|---:|---:|---:|
| Gate + up | 73.22 | 70.33 | 136.68 | 133.68 |
| Down | 19.52 | 17.66 | 35.29 | 33.57 |

## Replay

Use the [HIP environment](README.md#reproduction) and the [Ember capture](BATCH.md#replay).
Keep the original Vulkan build in its own directory. Each DLL reads shaders
from its configured build directory. Use an x64 Developer PowerShell.

~~~powershell
$rounded = 'build/trellis-hip/rounded-vk'
cmake -S . -B $rounded -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DQUANT_TRELLIS_ROUNDED_SQRT=ON
cmake --build $rounded --target nano_vulkan
cmake --build $out --target trellis_tiled
python -B "$src/check_ember.py" "$out/trellis_tiled.dll" $cache "$rounded/nano_vulkan.dll" --original-vk $vk
~~~

For paired timings add `--baseline` with the previous tiled HIP DLL.
The check fails on any packed mismatch against the selected resident
reference for either HIP build. The optional original shader and archived
host results are diagnostic controls. Other GPUs and drivers need their
own checks because other floating-point operations can also differ.
