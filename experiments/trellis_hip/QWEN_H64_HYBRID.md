# H64 partial-residency validation on the RX 9070 XT

The optional CPU build changes only the reconstruction of an H64 expert
row on an AVX2-capable host. A GPU cache hit still uses the HIP reader.
Use the [Windows setup](QWEN_H64_WINDOWS.md) and a single dedicated
Caldera checkout with the H64 CPU option. Keep the checkout unchanged
between the two builds. The tests run with the pinned ROCm 7.2.1 stack.

## Build and stage the two executables

Run in the Quantizame Esta root with an x64 developer PowerShell.
Set `$c` to the Caldera directory, `$b` to its dedicated Ninja output
directory, `$stage` to a new directory and `$model` to the official pack.
The server executable is overwritten by the second build, so save each
one with its corresponding configuration and HIP DLL.

```powershell
New-Item -ItemType Directory -ErrorAction Stop $stage
foreach ($variant in 'OFF','ON') {
    $flags = @()
    if ($variant -eq 'ON') { $flags += '--cpu-avx2' }
    python -EBs experiments/trellis_hip/build_qwen_caldera.py --caldera $c --out $b --sdk $env:HIP_PATH @flags
    if ($LASTEXITCODE) { throw "Build $variant failed" }
    $dest = Join-Path $stage $variant
    New-Item -ItemType Directory -ErrorAction Stop $dest
    Copy-Item "$c/bin/basalt.exe","$c/bin/amdhip64_7.dll","$b/h64-config.json","$b/h64-build.json","$b/CMakeCache.txt" -Destination $dest -ErrorAction Stop
}
```

Check that the CPU test logs include the AVX2 comparisons for 1 and 3
tokens. A host without AVX2 takes the portable path. Confirm the adapter
ordinal before setting HIP_VISIBLE_DEVICES. Stop other compute jobs first.

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
python -EBs experiments/trellis_hip/qwen_h64_hybrid.py --model $model --profile results/qwen4-caldera/h64-frequency.prof --baseline "$stage/OFF/basalt.exe" --candidate "$stage/ON/basalt.exe" --slots 4096 --out "$stage/check4096"
```

## Interpretation

This is a diagnostic ABBA block. A and B here refer to the portable
and AVX2 builds, respectively. Both use the same frequency ranking.
Each fresh process runs 16 greedy warm-up steps and 64 measured steps
of English0. These shorter requests use the frozen incident prompts.
They do not replace the five-request historical regression. The first
sequence is checked as strictly as the measured sequence.

The experiment fixes cache size, disables adaptive swaps and speculative
decoding, requests fixed scheduling costs and records both streams.
It requires the remaining experts in pinned RAM, zero file reads for
expert blobs during decode, zero PCIe expert offloads, identical hits,
worker count, greedy IDs and printed top-five scores. For this single
GPU path, with the cache already filled and no swaps, subtract cache
hits from 320 lookups per step to estimate CPU expert entries. These
are expert-token entries rather than a count of physical transfers.
The reported times include the cost of the diagnostics. One ABBA block
cannot establish a general speedup or quality equivalence. Retain all
failed runs. Use a fresh directory for a different configuration.

## Check the full vocabulary on a fixed prefix

Use the staged builds above with the official pack and verified corpus
under H64_WORK. Set `$scores` to a new output root. Run sequentially.

```powershell
foreach ($variant in 'OFF','ON') {
    python -EBs experiments/trellis_hip/qwen_caldera_eval.py --model h64 --engine "$stage/$variant/basalt.exe" --profile results/qwen4-caldera/h64-frequency.prof --slots 8192 --out "$scores/$variant" --count 1
    if ($LASTEXITCODE) { throw "Scoring failed for $variant" }
}
if ((Get-FileHash "$scores/OFF/rows.bin").Hash -ne (Get-FileHash "$scores/ON/rows.bin").Hash) {
    throw 'Different fixed-prefix rows'
}
```

Check run.json in both folders for the expected decoder, matching
placements, model and profile digests, and equal DONE cache counts.
One 256-token window gives 127 next-token distributions over 248,320
entries. The server follows the supplied prefix even if its own first
choice differs. Equal files establish identity only for the tested rows.
