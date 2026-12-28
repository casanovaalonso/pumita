# Qwen4 35B routed expert comparison

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

This is a layer experiment on a Radeon RX 9070 XT under Windows x64, HIP
SDK 6.4 and gfx1201. Both encoders start from the same **Qwen4-35B-A3B
Q4_K_M** GGUF. The experiment covers every routed gate, up and down matrix
in block 33. It leaves attention, the router and the shared expert untouched.
The [machine-readable report](../../results/trellis-amd/qwen4-layer33-sushi.json)
records timings, payload hashes, source tensor hashes and 24 paired windows.

The [follow-up experiments](QWEN_WIDTHS.md) compare wider beams and a
faster HIP implementation of PAIR1 on the same layer.

## Original results

| Metric | Trellis + LDLQ, HIP | Sushi PAIR1, CPU + HIP |
|---|---:|---:|
| Warm quantizer time | 3.653 s (median of 3) | 317.746 s (1 run) |
| CPU unpack and moment construction, separate | 24.643 s | 16.603 s |
| Payload | 216 MiB | 219.75 MiB |
| Effective bits per weight | 2.2500 | 2.2891 |
| Routed output relative L2 | 26.01% | 15.07% |
| Output cosine | 0.96591 | 0.98858 |
| Mean window relative L2 | 45.16% | 30.13% |
| Windows with lower relative L2 | 0/24 | 24/24 |
| Gate weight relative L2 | 39.96% | 27.86% |
| Up weight relative L2 | 39.93% | 27.94% |
| Down weight relative L2 | 42.28% | 29.79% |

Sushi reduced the global routed error by 42.1% with a 1.74% larger
payload. The six math windows account for 87.56% of the reference
squared norm. The ranking survives equal weighting of the windows.
The 87-fold difference in warm quantizer time includes CPU work and
batching differences. Neither the speed gap nor the error gap isolates
the effect of changing the trellis search.

## What was measured

[Caldera](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/stq_pack.py)
repacks existing STQ tiles. Its
[reader](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/stq.py)
provides the PAIR1 lookup table, permutation and independent weight decoder.
The producer used here is [Sushi](https://github.com/beamivalice/sushi/blob/28daacddf390e6a8be8b6a2a53c8b18a101247b7/src/bento/codecs/quantize.zig#L2098-L2138)
with an experimental local HIP search callback. Its CPU code performs
factorization, scale selection, feedback and refitting. Reported speed
applies only to these two implementations on this machine. It cannot
establish Caldera inference speed, Apple Metal encoding speed or the
quality of a community mixed-rate checkpoint.

* Our backend runs Trellis with 4,096 states, four surviving paths and
  LDLQ. It processes 16 experts per batch and shares the input factor
  between gate and up. Each block contains 64 weights in 18 bytes.
* Sushi uses PAIR1 with a 16-bit window, rate 36, full pin pass (64 pairs per side), automatic
  scales and seed 42. Each projection has its own factorization. The
  36 words per 256 weights cost 2.25 bits per weight. The two FP16
  scale vectors add 5,120 bytes per matrix. Both counts exclude containers.

Timing starts with dequantized FP32 weights and precomputed second
moments in host memory. It includes factorization, search, feedback,
packing and device transfers until the host payload is ready. Both
processes warm up first. Our time sums synchronized calls per pass over
all batches. Sushi reports one sum of 768 quantizer calls in a persistent
process, excluding FP32 moment normalization, input transpose and temporary file I/O. GGUF reading,
CPU moment construction, process startup, decoding and evaluation are
outside both timers. Some CPU verification overlapped the runs. The
figures describe practical paths with different batch sizes and CPU use.
They do not isolate search kernel throughput.

## Quality and checks

The [capture helper](../../tests/qwen4_capture.cpp) recorded router inputs
for 88 independent context resets of 256 tokens each. The first 64 windows
supply 16,384 calibration tokens. The other 24 are development data from
previous work, held out from both fits here. Each group of four evaluation
windows contains general text, mathematics, function source and function
documentation. Exact source-file duplicates are checked across the split.
No claim of semantic deduplication is made.

For each token, recompute the top eight routes from the FP32 router and
normalize the selected logits by softmax. For every expert use unweighted
input second moments for gate and up. For down use moments of
`SiLU(X Gᵀ) ⊙ (X Uᵀ)` computed from the source weights. The HIP backend
normalizes the sums on device. Sushi receives FP32 means. Each keeps its
own regularization and transform. Decode all 805,306,368 weights with
the respective reference decoder. For each token, combine the eight
expert outputs using fixed source probabilities and compare this sum to
the routed Q4_K_M output. 251 experts receive evaluation tokens and all
256 contribute to the weight metrics.

Global relative L2 is `||candidate − source||₂ / ||source||₂` over the
concatenated outputs. It gives more influence to high-energy windows.
The arithmetic mean of the per-window ratios gives every window equal
weight. Cosine uses the concatenated outputs. Weight errors are reported
in gate, up, down order. These measures cannot establish full-model
perplexity, KL divergence or degradation relative to BF16.

Expert 16 is nearest to the median calibration count, with 392 training
and 315 evaluation visits. The three Sushi CPU and HIP projection payloads
agree byte for byte there. The single-expert and batched encodings agree
for our backend. Our three full passes also agree exactly. Caldera's
pair-major layout round trip is checked before decoding each PAIR1 matrix.

## Reproduction

Use an x64 MSVC developer shell at the repository root with the patched
llama.cpp checkout, Python 3.11+, NumPy and GGUF dependencies. Follow
[the Sushi driver instructions](sushi_cpu/README.md) to fetch the pinned
sources and build the CPU and batch HIP executables and callback DLL.
CMake also offers the optional `TRELLIS_SUSHI=ON` target `sushi_gpu`.
Set `QWEN_GGUF` to the input GGUF. Use the existing capture directory
with `33.f32`, `manifest.json` and `0.txt` through `87.txt`. The inputs
and capture are local research artifacts and are not shipped. The
runner rejects a different capture digest. Use a fresh output directory
for a new run, with the callback DLL in it. Select the discrete adapter
for your own HIP device enumeration.

```powershell
$py = '.venv-agent/Scripts/python.exe'
$src = 'experiments/trellis_hip'
$out = 'build/trellis-hip/qwen33'
$trace = 'build/q4-trace'
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '1'
$env:HIP_VISIBLE_DEVICES = '1'  # discrete adapter on this test machine
$env:PYTHONPATH = "trace;.;../llama.cpp/gguf-py;tools;tests/reference;$src;experiments/ldlq_fp64"
$env:PATH = "$(Resolve-Path $out);$env:HIP_PATH/bin;$env:PATH"
cmake -S $src -B build/trellis-hip/verified-default -G Ninja
cmake --build build/trellis-hip/verified-default --target trellis_tiled
$dll = 'build/trellis-hip/verified-default/trellis_tiled.dll'
$common = @('--model', $env:QWEN_GGUF, '--trace', "$trace/33.f32", '--out', $out,
            '--caldera', 'build/stq-cpu/caldera')
& $py -B "$src/check_qwen_layer.py"
& $py -B "$src/qwen_layer.py" @common --dll $dll --mode export
& $py -B "$src/qwen_layer.py" @common --dll $dll --mode our --one
& $py -B "$src/qwen_layer.py" @common --dll $dll --mode our
foreach ($name in 'gate','up','down') {
    $h, $n, $m = 'input', 2048, 512
    if ($name -eq 'down') { $h, $n, $m = 'hidden', 512, 2048 }
    & build/stq-cpu/sushi-cpu-batch.exe "$out/one/$name.bin" "$out/one/$h.bin" `
        "$out/one/cpu-$name.bin" $n $m 42 $name
}
& $py -B "$src/qwen_sushi.py" @common --exe build/stq-cpu/sushi-hip-batch.exe
& $py -B "$src/qwen_compare.py" $out $trace "$out/comparison.json"
```
