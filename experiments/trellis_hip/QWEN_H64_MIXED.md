# Qwen4 per-expert H64 / scalar Q4 on HIP

This experiment changes stored weights. The Caldera placement profile only
controls residency. Both are fixed before inference. Router logits and top-k
selection remain live.

Use the [Windows runbook](QWEN_H64_WINDOWS.md) and build the [HIP Q4
encoder](QWEN_H64_MIXED_PROBE.md). The encoder needs the verified BF16
snapshot, inventory, H64 manifest, per-layer calibration receipts and the
Q4 DLL. It does not import Caldera. The packer lives in the matching
Caldera checkout and takes the original uniform H64 model as the base.
Build Caldera with its H64 table, then run the CPU and grouped HIP tests.
For a separate diagnostic tree, run build_qwen_caldera.py with the
same SDK and --configure-only to stage the verified runtime. Reconfigure
that tree with -DBASALT_H64_DIAGNOSTICS=ON, build trellis_h64_grouped
and run its --decode-check mode.

The [published D275 configuration](QWEN_D275.md) uses P=128 and F=32.
The commands below use the D275 configuration.

## Policy and bytes

The ordering is local to each layer. Rank by descending calibration counts,
breaking ties by ascending expert ID. The first P experts receive Q4 down.
Of those, the first F also receive Q4 gate and up. Only the quotas are
shared between layers. The three allowed layouts are as follows.

| Count per layer | Gate | Up | Down | Bytes per expert |
|---:|---|---|---|---:|
| 256 − P | H64 | H64 | H64 | 884736 |
| P − F | H64 | H64 | Q4 | 1146896 |
| F | Q4 | Q4 | Q4 | 1671216 |

Each H64 matrix occupies 294912 bytes. Each Q4 matrix has 16384 blocks
of 34 bytes plus a 16-byte role header. One block contains a positive
binary16 scale and 32 bytes of signed codes biased by eight, with even
columns in the low nibbles. No Hadamard transform applies to these Q4
weights. They come from BF16. The GPU byte stream must equal the host
reference. H64 matrices are copied unchanged.

At P=64 and F=16, 96 of 768 matrices per layer receive Q4. At P=96
and F=0 exactly the same number receive Q4, all down. Both yield
2.50 bits per routed weight including scales, 2.5000152587890625 with
headers. The 40-layer routed payload is 10066391040 bytes. File sizes
also depend on metadata and other sections. This policy does not use
STQ quantization or an STQ importance estimator.

At P=128 and F=32 (D275), 192 of 768 matrices per layer receive Q4.
The routed payload is 40 × (128 × 884736 + 96 × 1146896 + 32 × 1671216)
= 11,073,085,440 bytes. Divide by 40 × 256 × 3 × 2048 × 512 weights
and multiply by eight for 2.7500305 bits per weight including headers.

## Reproduce

Run in a configured x64 developer PowerShell from the quantizer root.
Use the isolated NumPy interpreter. Supply fresh output paths for every
new export. Set `$py`, `$bf16`, `$inventory`, `$banks`, `$dll`, `$uniform`,
`$out` (parent directory), `$env:H64_CALDERA` and `$env:H64_WORK` as in the
linked guides. Select the verified gfx1201 ordinal. Run only one GPU job
at a time.

```powershell
$tools = "experiments/trellis_hip"
$c = $env:H64_CALDERA
$source = Join-Path $out "selected"
$pack = Join-Path $out "qwen4-mixed.basalt"
& $py -EBs "$tools/qwen_h64_mixed_encode.py" --root $bf16 --inventory $inventory --banks $banks --dll $dll --out $source --premium 128 --full 32
if ($LASTEXITCODE) { throw "Encode failed" }
& $py -EBs "$c/tools/convert/trellis_h64_mixed.py" --base $uniform --source $source --premium 128 --out $pack
if ($LASTEXITCODE) { throw "Packing failed" }
$sha = (Get-FileHash -LiteralPath $pack).Hash.ToLowerInvariant()
& "$build/trellis_h64_cpu.exe" --verify-mixed $pack
if ($LASTEXITCODE) { throw "Reader rejected model" }
$control = "$c/data/profiles/qwen4exp-40x256.prof"
& $py -EBs "$tools/qwen_caldera_eval.py" --model mixed --mixed-pack $pack --mixed-sha256 $sha --profile $control --start 64 --count 64 --max-context 512 --out "$out/scores-mixed"
if ($LASTEXITCODE) { throw "Scoring failed" }
```

Set `$build` above to the Caldera CMake build directory. Repeat the last
evaluation with `--model stq` and `--model h64`, omitting the two mixed
arguments and using distinct outputs. Keep the executable, profile,
context, SDK and window range identical. Supply BF16 rows for the same
windows using the reference workflow. Record and verify the BF16
receipts separately. Four 64-window score files need 32.3 GB decimal.

```powershell
& $py -EBs "$tools/qwen_bf16_metrics.py" --reference $reference --corpus "$env:H64_WORK/corpus/eval.i32" --h64 "$out/scores-h64" --stq "$out/scores-stq" --mixed "$out/scores-mixed" --mixed-pack $pack --out "$out/quality.json"
```

## Frozen MMLU development subset

Use the expanded 712-question input fixture. Extract the existing
456 MMLU questions in order, eight per subject. Each forced prefix
is evaluated with zero examples and no chat template. Choose the most
probable of the four single-letter continuations. Keep the resulting
per-item files for paired comparisons. This is a development panel.
The full MMLU test has 14042 questions.

```powershell
& $py -EBs "$tools/qwen_task_data.py" --mmlu-from $expandedInputs --out "$out/mmlu.jsonl"
if ($LASTEXITCODE) { throw "Unrecognized panel" }
$models = @{mixed=$pack; h64=$uniform; stq=$env:H64_STQ_PACK}
foreach ($arm in "mixed", "h64", "stq") {
    & $py -EBs "$tools/qwen_caldera_tasks.py" --engine "$c/bin/basalt.exe" --model $models[$arm] --inputs "$out/mmlu.jsonl" --out "$out/tasks/$arm"
    if ($LASTEXITCODE) { throw "Scoring failed for $arm" }
}
& $py -EBs "$tools/qwen_task_report.py" --inputs "$out/mmlu.jsonl" --runs "$out/tasks"
```

Check the three reported pack hashes against the intended model files.
The report validates question alignment and a common engine. A folder
name alone cannot identify the mixed policy.
