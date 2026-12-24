# Qwen4-35B-A3B full-model benchmarks

For HIP inference with the Caldera fork, see the
[512-token H64 and STQ comparison](../experiments/trellis_hip/QWEN_DECODE_512.md)
and [MMLU and ARC-Challenge development subsets](../experiments/trellis_hip/QWEN_MIXED.md).
The measurements below cover the separate GGUF workflow.

The public weight-only command reduced a 36.08 GB Q4_K_M text model to 25.30 GB on a Radeon RX 9070 XT. That saves **29.88%** of the file. The reference was already quantized. These measurements describe the extra loss from requantization. The first table covers the default conversion only.

| Measurement | Q4_K_M | Trellis2 | Change |
|---|---:|---:|---:|
| WikiText-2 raw test perplexity | 7.6542 | 9.6749 | +26.40% |
| ARC-Challenge zero-shot accuracy | 675/1,172 | 634/1,172 | −3.50 pp |
| ARC-Challenge length-normalized accuracy | 719/1,172 | 665/1,172 | −4.61 pp |
| Development perplexity, 2,048 new documents | 5.0476 | 5.9825 | +18.52% |
| Forward KL from Q4_K_M, nats per target | 0 | 0.3865 | +0.3865 |

[Run hashes, scores and confidence intervals](../results/trellis-amd/qwen4-35b-a3b-benchmarks.json)

## Standard datasets

- [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip). The patched llama-perplexity processed all 580 complete 512-token chunks in test order. Each scored 255 next tokens after the context prefix, for 147,900 targets. The trailing partial chunk is excluded. Run evaluation/run_wiki.ps1 with -SourcePath and -CandidatePath after staging the binary and extracted test file in build/wiki.
- [ARC-Challenge test](https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet). A local implementation follows the [lm-eval task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/arc). It scores all 4,687 answer continuations after the plain question and answer prompt. Sum token log probabilities for accuracy and divide that sum by the original answer character count for normalized accuracy. Both models produced identical input token IDs. Shared-prefix reuse failed a numerical check on Q4 by up to 1.3915 nats. The reported run resets state before every option. This is a local zero-shot evaluation, not an official leaderboard submission.

## Development sample

| Domain (512 windows each) | Q4_K_M PPL | Trellis2 PPL | Increase | KL |
|---|---:|---:|---:|---:|
| Code | 2.5514 | 2.8046 | 9.92% | 0.2231 |
| Math | 4.2108 | 4.7676 | 13.22% | 0.2104 |
| English prose | 7.4415 | 9.1556 | 23.03% | 0.5022 |
| Spanish prose | 8.1196 | 10.4634 | 28.87% | 0.6103 |

This sample excludes the earlier 220 documents. It uses the next eligible documents in source order after the protected V01 selection. The historical exclusion index uses the pinned Qwen3 tokenizer. Qwen4 windows with a common contiguous 32-token span within this sample or against the earlier pool were excluded.

Both models started each document with an empty cache. Each received the first 256 tokens without special tokens. Rows 128–254 predict tokens 129–255, for 260,096 scored targets. KL covers all 248,320 vocabulary entries. The 95% percentile intervals from 10,000 paired document resamples within domains are +17.94% to +19.12% for the perplexity change and 0.3796 to 0.3934 for KL. These intervals describe sampling variability within this corpus. They do not measure conversational ability or cover dataset shift.

## LDLQ and shared experts on 512 paired documents

This experiment uses the first 512 of the 2,048 development documents above,
128 per domain. The [four full-model runs](../results/trellis-amd/qwen4-35b-ldlq-shared.json)
share the same 65,024 prediction targets and identical Q4_K_M reference logits.
The default row in the README is recomputed on this subset. The
[original 220-document pilot](../results/trellis-amd/qwen4-35b-a3b-q4km-trellis2.json)
used a separate sample.

LDLQ uses input correlations to compensate for earlier quantization errors.
Calibration used 1,024 separate 256-token windows, evenly divided between
English prose, Spanish prose, math and code. We accumulated second moments
in four batches across 240 projections in the 40 active blocks. Routed experts
shared one moment per projection. The auxiliary prediction block received
no calibration. The two shared-expert variants restored all 123 shared
projections from the source GGUF, including the three auxiliary projections.

The combined model reduced perplexity by 8.86% versus the default conversion
(95% interval 8.08–9.62%) and reduced KL on 485 of 512 documents. Relative to
Q4_K_M, its perplexity was still 8.38% higher (7.50–9.27%). Intervals use
10,000 paired document resamples within domains. These are exploratory
comparisons. The data and model weights are not bundled.

The replay instructions below cover the default model. The experimental
run used a separate streaming calibration and shared-weight restoration path.

## Replay

Use the same patched llama.cpp build for all three runners. Compile tests/moe_arc.cpp and tests/moe_logits.cpp as C++20 with the fork include and ggml/include directories, linking llama, ggml, ggml-base and ggml-cpu. Place the executables and runtime DLLs in build/arc and build/moe-eval respectively. Use Python 3.12 with NumPy and PyArrow. The development replay also requires local V01 custody data, the historical tokenizer, previous window manifest and GGUF audit. Those data are not bundled.

~~~powershell
$env:GGML_VK_DISABLE_COOPMAT_MAINTENANCE1 = "1"
./evaluation/run_wiki.ps1 -SourcePath $source -CandidatePath $candidate
python -m evaluation.moe_arc build/arc/direct --q4km $source --trellis2 $candidate --layers 99 --direct
python -m evaluation.moe_corpus --gguf $source
python -m evaluation.moe_scores build/moe-eval/moe_logits.exe $source $candidate build/expanded-data/strict/docs build/expanded-data/strict/originals.json build/qwen4-35b-audit.json build/moe-eval/pair2048 --count 2048 --chunk 32
python -m evaluation.moe_intervals build/moe-eval/pair2048 --per-domain 512
~~~
