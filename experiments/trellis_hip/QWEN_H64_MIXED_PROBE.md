# Qwen4 mixed down projection diagnostic

This is a fixed-route error experiment. It does not write a Caldera
model or enable a new format in the server. Keep production banks read-only.

Use the [Windows setup](QWEN_H64_WINDOWS.md) and its fixed-route trace
requirements. Start an x64 Visual Studio developer shell with HIP_PATH
pointing to the Windows 7.2.1 SDK. Select one visible gfx1201 device.
Use the isolated NumPy environment. From the repository root, set
`$bf16` to the verified original snapshot, `$inventory` to its inventory
JSON, `$banks` to the H64 export with its 40 binary banks and per-layer
calibration receipts, and `$trace` to a matching trace directory with
inputs, expert IDs and routing weights for all 40 layers. These large
inputs are external. Keep the trace and input hashes with the report.

```powershell
$tools = "experiments/trellis_hip"
$probe = Join-Path $env:H64_WORK "mixed-probe"
$env:HIP_VISIBLE_DEVICES = "0" # verify the physical adapter first
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
cmake "-DOUT=$probe" -P "$tools/build_qwen_mixed_probe.cmake"
if ($LASTEXITCODE) { throw "Probe build failed" }
python -EBs "$tools/qwen_h64_mixed_probe.py" --root $bf16 --inventory $inventory --banks $banks --trace $trace --trace-start 175 --rows 16 --premium 96 192 --draws 16 --seed 9070 --dll "$probe/qwen_mixed_probe.dll" --out "$probe/trial.json"
if ($LASTEXITCODE) { throw "Probe failed" }
```

Choose a fresh output file for every attempt. The HIP library packs each
active down matrix directly from source weights. Each row is split into
groups of 64. Store one FP16 scale and 32 bytes of paired 4-bit values.
The scale is max(−min/8, max/7), clamped below at 2⁻²⁴ for nonzero
blocks. An all-zero block uses 1. Divide by the stored scale, round to
nearest even, clamp to [−8, 7] and add 8. Even positions occupy low
nibbles. Every byte must match a NumPy reference before CPU replay.
This scalar quantizer uses 4.25 bits per weight including scales.

Gate and up stay H64. Each promoted down matrix adds 262144 bytes.
For k promotions per layer the expert payload uses 2.25 + 2k/(3 × 256)
bits per weight. The estimate excludes a selection map, alignment,
other tensors and runtime memory. Only active matrices are materialized.

Rank experts within each layer by descending calibration count, then
ascending ID. Each random draw uses the same quota, with nested masks
from one permutation per layer and draw. Compare the pooled relative
L2 error of the weighted sum against BF16 for the named frequency masks,
the individual random draws and both endpoints. Count promoted calls
with `premium_hits`. A trace can overrepresent individual routes.
Random draws quantify allocation sensitivity on this trace only.
They cannot establish language quality, throughput or memory residency.
