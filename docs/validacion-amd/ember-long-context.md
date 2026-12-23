# Ember 2B long-context retrieval

The [model card](https://huggingface.co/Liquor-06/Ember-2B-base/blob/469b555a1583042b7cc22fb81b91322b81fc9843/README.md)
identifies the final S3 checkpoint (step 2862) as FP32. The following results
belong to the author. No RCO long-context scores are available here. The
[upstream evaluation directory](https://github.com/Zihao-Wu06/Ember-2B-base/tree/0a490ae4a41762ec437693d39aed460c231e6a61/runs/mac_eval)
contains the scripts and per-prompt answers used for this audit.

| Target context | Passkey | Single key | Multiple keys | Multiple values | Retrieval mean |
|---|---:|---:|---:|---:|---:|
| 131,072 | 50/50 | 99% | 79% | 53% | 77.0% |
| 262,144 | 50/50 | 94% | 76% | 47.25% | 72.42% |

## Passkey

Use the 131,072 rows of `passkey_long_s3_0002862.json` and all rows of
`passkey256k50_s3.json`. Rebuild each prompt with `long_ctx.passkey_ids`
using its recorded length, depth and key. Each length has five keys per
depth from 5% through 95% in steps of ten percentage points. Python's
`random.Random(0)` also reproduces these keys if the 128K run consumes the
50 preceding 64K draws and the 256K run starts a new stream. Greedily
decode up to eight tokens and score the first five-digit match. The
recorded answers reproduce all 100 hits.

All reconstructed prompts matched the logged token counts. The two
tokenizer JSON files in the model and source checkouts parse identically.
The following SHA-256 values identify the locally reconstructed inputs
concatenated in log order, encoded as little-endian uint32 including the
leading token 0. Upstream does not provide hashes for comparison.

| Tokens per prompt | SHA-256 for 50 prompts |
|---:|---|
| 131,058 | `6c648deace81841b1cd7951371ed685d9e29f2d9a24f7ed9f1193cae4a734d95` |
| 262,122 | `7926b6efb91e7ad8f3b4f8f2668cc9bca8a4ad609fcbde28d075b9bc8bf142d7` |

## Synthetic retrieval

Recomputed all 600 scores in `ruler128k_n100_s3.json` and
`ruler256k_n100_s3.json` from the saved outputs and target strings.
`ruler_lite.py` runs 100 examples per task at each length and measures
the fraction of requested strings present in the answer. The first two
tasks allow 16 generated tokens and the four-value task allows 48.
The table averages unrounded per-example scores. The author's 256K
four-value summary rounds to 47.2%. These runs exclude variable tracking
and cover only three tasks from the lightweight suite.

The background sentences come from up to 400 documents each in the
validation tails of `data/bins_main/wiki_en` and `data/bins_main/en_web`.
Neither token stream is in the pinned checkout. The result files contain
targets, lengths and answers but omit the prompt tokens. Using another
corpus would change the experiment. Windows replay also needs
`--workers 0` to avoid the script's Unix-only fork pool.

## Memory and compute checks before replay

The [packed reader](ember-rco.md) expands weights to FP32. For one prompt,
six attention layers with two KV heads of width 128 require 12,288 bytes
of KV cache per token, about 1.5 GiB at 128K or 3 GiB at 256K. This excludes
weights, activations and temporary buffers. With the default 32,768-query
prefill in `decode.py`, materializing eight FP32 attention score matrices
at the end would require roughly 128 or 256 GiB respectively. These are
conditional estimates, not measured allocations. Verify memory-efficient
attention or tile the queries before using a 16 GiB GPU. Preserve cached
KDA state, attention position scaling and Engram history across chunks.
The existing CPU-style reference recurrence loops over every token in 18
layers. The passkey suite alone contains 19,659,000 input tokens.
