# Qwen4 layer 33 on HIP

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

[Original comparison and input protocol](QWEN_LAYER.md) · [Width sweep](../../results/trellis-amd/qwen4-layer33-widths.json) · [PAIR1 device measurements](../../results/trellis-amd/qwen4-layer33-device.json)

## Decision

Use **32 surviving paths and three scale seeds** for the next quality
experiment with the current reader. Keep four as the default. The best
compatible result costs 2.74 times as much as four paths and lowers the
routed output error by 14.0% relative. It meets the 15 second time budget
for warm quantizer calls. It misses the 15% local error target.

| Configuration | Seconds | Global relative L2 | Mean window relative L2 | Cosine |
|---|---:|---:|---:|---:|
| 4 paths | 3.32 | 26.01% | 45.16% | 0.96591 |
| 8 paths | 3.97 | 24.17% | 41.96% | 0.97080 |
| 16 paths | 5.38 | 22.97% | 40.24% | 0.97359 |
| 32 paths | 9.12 | 22.37% | 39.32% | 0.97508 |
| 16 paths, nine scale seeds | 9.60 | 22.85% | 39.68% | 0.97404 |
| 16 paths, signed H128 output | 5.38 | 23.19% | 40.47% | 0.97324 |
| Sushi PAIR1, HIP | 91.74 | 15.07% | 30.13% | 0.98858 |

All Trellis variants use 216 MiB. PAIR1 uses 219.75 MiB. These are expert
payload sizes. The reference is local Q4_K_M. No BF16 comparison, full-model
inference or perplexity test was performed. The 24 windows are development
data reused across decisions. Warm times exclude collecting activations,
unpacking GGUF, accumulating moments and evaluating the result. Trellis
uses three batch-summed passes, each required to produce identical bytes.
The new four-path control reproduces the original digest. Wall time varies
between runs. PAIR1 uses one warm pass, one projection at a time.

## What changed

* Each HIP subgroup holds one candidate per lane. At each step we sort
  the four columns of extensions and merge the smallest costs. Equal
  costs use parent rank and symbol. Wider searches retain the original
  state transitions, three RMS multipliers (0.8, 1, 1.2), fitted FP16
  scales and LDLQ feedback. The scalar CPU oracle checks all three final
  paths on random rows, exact ties and a partial workgroup.
* The nine-seed arm adds 0.6, 0.7, 0.9, 1.1, 1.3 and 1.4. At 16 paths
  this improves 19 windows out of 24. Spending the same time on 32 paths
  instead yields a smaller global error. This tests the starting grid,
  independently of Sushi's global scale and output-channel refit.
* Adding a signed H128 on the output axis to the existing input H64
  improves one window out of 24 against width 16. The decoder must undo
  this extra transform. Treat these payloads as experimental only. This
  isolates output mixing without reproducing Sushi's two H128 transforms
  and channel normalization.
* Sushi wins on every window against every tested Trellis variant. The
  GPU path runs the signed transforms, FP64 Cholesky and block solve,
  scale trial scoring, PAIR1 search, LDLQ feedback, packing and FP16
  refit. Host code supplies deterministic signs and the Caldera lookup
  table, checks pivots and chooses the scalar scale from trial scores.
  Allocations, transfers and synchronization are timed. Weight transpose
  and moment normalization are outside its timer, as in the original run.

The new path took 91.74 seconds against 317.75 seconds for the hybrid
run, a 3.46x speedup. All 768 outputs match the hybrid pack byte for byte,
so its independently decoded quality scores apply directly. The pure Zig
CPU check covers one expert. CPU control flow and the shape-specific
kernels make this a research implementation. The full run used the DLL
recorded in the device report. A subsequent null-pointer guard on the
optional diagnostic capture was checked on the three control matrices.

## Reproduction

Start from the [original experiment](QWEN_LAYER.md) and its PowerShell
variables. Use a fresh build root to preserve existing controls. The
CPU dump step emits the fixed sign inputs, eight intermediate arrays or
scalars and three output fields per projection for expert 16. The full
run compares each of 768 payloads with the earlier hybrid implementation.

```powershell
$base = 'build/trellis-hip'
$common = @('--model', $env:QWEN_GGUF, '--trace', "$trace/33.f32")
foreach ($id in '4','8','16','32','16g9','16h') {
    $width = $id -replace 'g9|h',''
    $seeds = if ($id -eq '16g9') { 9 } else { 3 }
    $dir = if ($id -eq '4') { "$base/verified-default" } else { "$base/qwen-w$id" }
    cmake -S $src -B $dir -G Ninja "-DTRELLIS_BEAM_WIDTH=$width" "-DTRELLIS_SCALE_TRIALS=$seeds"
    cmake --build $dir --target trellis_tiled
    $dll = "$dir/trellis_tiled.dll"
    & $py -B "$src/check_wide.py" $dll $width --grid $seeds
    $extra = @()
    if ($id -eq '16h') {
        & $py -B "$src/check_output_rotation.py"
        & $py -B "$src/check_output_hip.py" $dll
        $extra = @('--output-h128')
    }
    & $py -B "$src/qwen_layer.py" @common --out "$base/qwen33-w$id" --dll $dll `
        --caldera build/stq-cpu/caldera --mode our @extra
}
& $py -B "$src/qwen_widths.py" --model $env:QWEN_GGUF --output "$base/widths.json"
& $py -B "$src/sushi_cpu/dump.py" --root $out
cmake -S $src -B "$base/sushi-check" -G Ninja -DTRELLIS_SUSHI=ON
cmake --build "$base/sushi-check" --target stq_device
& $py -B "$src/qwen_device.py" @common --out $out --dll "$base/sushi-check/stq_device.dll" --layer
```
