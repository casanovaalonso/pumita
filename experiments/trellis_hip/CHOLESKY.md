# FP64 Cholesky on 32-column tiles

This is a matrix experiment on Windows, RX 9070 XT, HIP 6.4 and stock
SmolLM2-135M-Instruct layer 0 projections. It starts with two synthetic
second moments. It excludes text processing, model conversion, inference
and cold initialization. The public converter is unchanged.

## Measurements

[Raw results](../../results/trellis-amd/smol-tiled-cholesky.json) include 36
timed rounds. Each round rotates the order of six arms, with one warmup
per arm before timing. Times include transfers. Lower-factor snapshots,
hashing and comparison run after the timer stops. Each column reports
an independent median in milliseconds.

| Preparation and encoding | Prepare | Encode | Total |
| --- | ---: | ---: | ---: |
| hipSOLVER and Vulkan | 34.63 | 38.73 | 73.10 |
| Resident HIP with hipSOLVER | 20.55 | 10.96 | 31.54 |
| Resident HIP with tiled Cholesky | 11.34 | 11.04 | 22.46 |
| hipSOLVER and Vulkan, paired gate/up | 34.58 | 34.94 | 69.36 |
| Resident HIP with hipSOLVER, paired | 20.61 | 11.06 | 31.59 |
| Resident HIP with tiled Cholesky, paired | 11.38 | 10.88 | 22.24 |

With separate projections, tiled Cholesky reduced preparation time by
44.82% and total time by 28.79% versus resident hipSOLVER. Both variants
validate the full Gram on device before rotating it. All 36 rounds favored
the tiled version. Relative to the hybrid path the total speedup was
3.25x. The paired comparison yielded 3.12x. These ratios cover only the
measured dimensions, hardware and software.

## Implementation and checks

[The native alternative](cholesky.hpp) factors one 32-column diagonal
tile at a time, solves each remaining row using wave-local broadcasts
and updates the trailing lower triangle with rank-32 products. The first
invalid pivot is retained in device status. Keep hipSOLVER available in
a separate DLL for comparison. No change to the Trellis search, damping
policy, bit budget or output layout is required.

- The fitted blocks matched the host reference for each layer 0 arm.
  Fingerprints were stable within each arm and width. Different valid
  FP64 reduction orders can have different factor fingerprints.
- The [factor checker](check_factor.py) verified 16 cases per backend.
  Maximum relative Frobenius residuals were 7.77e-16 or less for tiled
  Cholesky and 7.37e-16 or less for hipSOLVER. Invalid symmetry, nonfinite
  data and stale state after a failed native call are checked separately.
- [Eight fresh processes](../../results/trellis-amd/smol-tiled-cold.json)
  reproduced the pinned Vulkan hash of layer 1 down on first use, reuse
  and refactorization. Four processes interleaved Vulkan work.
- [Nine extra projections](../../results/trellis-amd/smol-tiled-layers.json)
  matched resident Vulkan on all 900 trials. The strict host check still
  exits 1 because three of 124,416 distinct blocks differ by one FP16
  scale step in down. No symbol streams changed.
- [An earlier 12-round run](../../results/trellis-amd/smol-tiled-outlier.json)
  recorded 280 different gate blocks and 204 different up blocks in the
  paired hybrid control in round 9. This preceded the factor snapshot
  instrumentation. It is separate from the historical layer 1 outlier.
  Neither cause has been established. No anomalous round was dropped
  from either report. Keep both paths experimental.

## Replay

From the repository root, follow the [build and environment setup](README.md#reproduction).
Rebuild both DLLs together because the wrapper now requires the factor
snapshot ABI. Only the diagnostic path copies the full factor back.

~~~powershell
$tile = "$out/trellis_tiled.dll"
python -B "$src/check_factor.py" $tile
python -B "$src/check_factor.py" "$out/trellis.dll"
python -B "$src/check.py" $tile $vk
python -B "$src/compare.py" "$out/gram.dll" $vk "$out/trellis.dll" --tiled-dll $tile --rounds 36
python -B "$src/cold.py" $tile --runs 8 --vulkan $vk
python -B "$src/other_layers.py" $tile $vk
~~~
