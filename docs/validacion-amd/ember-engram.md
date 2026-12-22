# Ember Engram development experiment

This internal experiment isolates the two learned n-gram lookup tables of
[Ember-2B-base](https://huggingface.co/Liquor-06/Ember-2B-base/tree/469b555a1583042b7cc22fb81b91322b81fc9843).
All other weights, including the MoE projections and routers, stay in FP32.
The reference runtime is the Apache-2.0
[Ember implementation](https://github.com/Zihao-Wu06/Ember-2B-base/tree/0a490ae4a41762ec437693d39aed460c231e6a61)
on PyTorch ROCm. This experiment does not add a llama.cpp architecture or
produce a deployable GGUF.

## Measurement

Each table row has 40 values. Affine quantization uses a minimum and a step
stored in little-endian FP16. For a b-bit row, compute the step in FP32 as
(maximum minus minimum) divided by (2^b minus one). Round codes to nearest
even in FP32 before storing the rounded header. For a constant row, store
zero step and zero codes. Pack codes from low to high bits within each byte.
A bit mask in source row order precedes all 2-bit rows, then all 4-bit rows.
Rows within each subgroup stay in source order. The mask is included even
for uniform controls. Dimensions come from the checkpoint.

The mixed policy gives floor(rows / 4) rows per table four bits, all others
two bits. Rank by lookup count in calibration, breaking ties by row ID. A
single random control uses NumPy seed 20261222 plus the table index with
the same number of upgrades. All rows are encoded and decoded. Only the
development lookups are cached for each candidate because Ember computes
indices from token IDs alone. The evaluator checks the original CPU gathers
against the original GPU gathers in every batch. Subsequent attention, router
and expert computations are rerun for every variant. Encoded sizes include
all row metadata and exclude the rest of the model. The forward pass still
uses FP32 lookups and does not measure a compressed runtime's memory use.

Use the historical URL/repository/text-component partition of the pinned
English prose, code and math sources. The Granite split supplies only document
membership. Retokenize with Ember. Sample one contiguous window per selected
document from the first 4,096 characters, with no added boundary token.
Round robin across shards and discard exact repeated token windows.
The fit set contains 16,384 windows of 128 tokens. Development contains
512 other windows of 128 tokens. N-gram context restarts in every window.
Measure next-token perplexity and KL(FP32 || candidate) over 65,024 targets
using natural logs. The data are for development and cannot establish
quality on other models, long contexts or an untouched test set.

## Local replay

Prerequisites include the three pinned Parquet files in data/english and
the existing build/granite-split-21.npz from scripts/granite_split.py.
Place the five official safetensors shards, index, config and tokenizer from
the pinned revision in build/ember-2b. Check out the exact Ember source
revision linked above in build/ember-2b/source. Use a clean checkout and
review its Python code before running. The driver validates the indexed
tensor inventory and SHA-256 digests. It selects the reference KDA recurrence,
batched MoE, shifted causal convolutions and the PyTorch SDPA backend order.
The shifted convolutions avoid an observed MIOpen cache permission failure.

Tested dependency versions include Python 3.12, torch 2.9.1+rocmsdk20260116,
NumPy 2.4.1, tokenizers 0.22.2, safetensors 0.7.0 and PyArrow 26.0.1.

~~~powershell
$env:PYTHONPATH = "."
$env:OPENBLAS_NUM_THREADS = "1"
.venv-agent/Scripts/python.exe -B -m unittest discover -s tests -p test_ember_tables.py
.venv-agent/Scripts/python.exe -B scripts/ember_windows.py build/ember-2b/windows.npz
.venv-agent/Scripts/python.exe -B tests/reference/ember_eval.py --check
.venv-agent/Scripts/python.exe -B tests/reference/ember_eval.py --out build/ember-2b/table-dev.json
~~~

Use fresh output paths. The evaluator expects windows.npz in build/ember-2b.
The short check exercises the first trained table and exact CPU/GPU index
agreement for both tables. The development run also checks a 16-token
calibration prefix on CPU and GPU before scoring. This is a smoke check
and does not prove full numerical equivalence.

## Development results on RX 9070 XT

[Per-window scores, packed payload hashes and timings](../../results/trellis-amd/ember-engram-dev.json).
Both tables together contain 12,486,606 rows and 499,464,240 parameters.
Table payload sizes below are decimal MB. The code width excludes headers.

| Table policy | MB | PPL | KL from FP32 (nats) |
|---|---:|---:|---:|
| Original FP32 | 1997.86 | 14.89053 | 0 |
| Uniform 2-bit | 176.37 | 15.04114 | 0.011336 |
| Random mixed | 207.59 | 14.99776 | 0.008579 |
| Frequency mixed | 207.59 | 14.97930 | 0.006878 |
| Uniform 4-bit | 301.24 | 14.89217 | 0.000715 |

At equal size the frequency policy lowered mean KL by 19.83% compared with
one random allocation. It won on KL in 449 of 512 windows and on NLL in
266. The protected rows captured 65.22% of fit and 55.81% of development
lookups. Uniform 4-bit costs 93.65 MB more than mixed and is the quality
control for future experiments. Changing the code width for 40-value rows
has different overhead than for Qwen's 128-value rows.

The short CPU/GPU relative logit L2 difference was 4.53e-7. The table
round trips and lookup preparation took 39.96 s and the five-arm evaluation
took 163.56 s, excluding downloads, weight loading and the parity probe.
