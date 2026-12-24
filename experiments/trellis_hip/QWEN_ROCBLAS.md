# Qwen4 BF16 expert preparation on HIP

This is an isolated experiment for the [BF16 sweep](QWEN_BF16.md).
The active encoder stays on the NumPy reference. The candidate DLL is
built separately and the benchmark never publishes an expert bank.

## Data flow

A layer contains 256 experts, each with a 2048-wide input and a 512-wide
hidden state. The CPU preserves teacher token order by grouping the
top-eight assignments into one index array and 257 offsets. Upload the
262,144 BF16 input rows (1 GiB), all three BF16 weight matrices for each
expert (1.5 GiB per layer) and the flattened route indices (8 MiB) once
per timed run. Offsets and normalization counts stay on the host.

For each expert, gather its rows as FP32 into X. With the original gate
and up matrices stacked in W, compute

    G = Xᵀ X
    [V, U] = X Wᵀ
    H = (V / (1 + exp(-clip(V, -80, 80)))) ⊙ U
    D = Hᵀ H

The three SGEMMs use FP32, default math and disallow atomic reductions.
The SDK 6.4 deprecation warning concerns the explicit atomics setter.
Both Gram matrices are raw sums. The same adaptive FP64 factorization
normalizes them by the actual count and applies the reference damping.
An empty group uses identities and count one. No expert borrows rows
from another. BF16 widening is an exact bit shift. SGEMM reduction order
and the exponential can still change FP32 rounding.

A nonblocking producer stream gathers and projects rows and prepares
16 experts per group. It reuses scratch sized for the busiest expert.
A second stream waits for the group's ready event before consuming its
FP32 weights and Grams directly via the existing factor and encoder
device entry points. Both schedules use the same circular Viterbi,
reranking and scale refinement. At depth two the producer can work one
group ahead. At depth one it waits for each receipt. Completion events
protect buffer reuse and pinned host output. The host checks factor
status and packed scales and interleaves gate, up and down in original
expert order. Only packed blocks and status flags come back during
timing. Raw Gram readback is a separate diagnostic.

## Reproduce

Use the Windows HIP 6.4 SDK with the rocBLAS library and matching
Tensile files. In a Visual Studio developer PowerShell at repository
root with the BF16 worker environment and dependencies installed:

```powershell
$build = "build/trellis-hip/qwen-rocblas"
cmake -S experiments/trellis_hip -B $build -G Ninja -DTRELLIS_QWEN_ROCBLAS=ON
cmake --build $build --target qwen_rocblas -j 1
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "1"  # Select the actual discrete GPU index on this host
$env:OPENBLAS_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "6"
$env:PYTHONPATH = "experiments/trellis_hip;tools;tests/reference;../llama.cpp/gguf-py"
python -B -u experiments/trellis_hip/qwen_rocblas.py --layer 3 --rounds 3 --report "$build/layer-03.json"
```

The driver requires a completed 40-layer sweep, the original control
DLL, a fresh report filename and exclusive ownership of the worker's
GPU lock. Keep other GPU loads stopped. Verify the SDK device index
before running. Layer 3 is zero-based. The report includes both DLL
hashes, source and capture identities, route counts and hashes of
each timed bank.

## Interpretation

1. A sparse hand-computed example checks routing, an empty expert,
   gate/up layout and SwiGLU. A separate probe compares input and
   hidden Grams for the least, median and most routed experts against
   NumPy. Inspect relative Frobenius errors, maximum absolute errors,
   bit equality and asymmetry.
2. Run the existing NumPy + HIP path, resident HIP at depth one and
   resident HIP at depth two in rotating order. All repeat the first
   group's factorization and encoding on unchanged moments. Each fresh
   control must reproduce the archived bank. HIP schedules and repeated
   trials must be byte-identical to each other.
3. Compare all 226,492,416 packed bytes with the control. Report changes
   to scales and symbols separately. Changed-block relative L2 only
   covers blocks that differ. A differing bank leaves a diagnostic
   report and exits unsuccessfully. Keep the existing encoder in use.
   Local differences alone cannot establish model-level PPL or KL.
4. Compare median host elapsed time per expert bank, including setup,
   transfers, moment construction, LDLQ, encoding and output retrieval.
   Exclude teacher capture, initial integrity checks, diagnostics and
   final publication. Producer and consumer event durations can overlap.
   Do not add them. The control-to-overlap ratio measures all changes
   together. The serial-to-overlap ratio isolates scheduling at fixed
   device residency. Neither measures inference throughput.
