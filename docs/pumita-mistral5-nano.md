# Mistral 5 Nano routed experts

Pumita's `mistral5_nano` adapter reads the official
`mistralai/NemoChonk-Nano-95B-A7B-Preview` release at revision
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`. The repository was public and
**ungated** when checked on 2026-12-25. This access status comes from the
[official Hugging Face model API](https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/revision/001e8a39c5a0559a4da5683056bcc5547f0a2a18?blobs=true).

The source is already MXFP4. Reconstructing float32 values from that source
does not recover pre-quantization BF16 weights. A later Pumita encoding is a
requantization of the published MXFP4 experts. The
[official model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
identifies its published precision as MXFP4.

## Architecture and verified metadata

The native release uses `params.json` and
`consolidated.safetensors.index.json`, rather than the Hugging Face
`config.json`/`model.safetensors.index.json` names. Its configuration specifies
72 hybrid sublayers, hidden width 3072, 512 routed experts, top-10 routing,
latent expert width 768 and expert intermediate width 4096. Experts have two
projections, `w1`/up and `w2`/down, with tanh-clamped squared ReLU. The shared
expert and latent input/output projections remain separate. These fields are
in the [official pinned params.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/params.json).

The actual index contains 28 main-model routed MoE layers, each with 512
experts. The adapter exposes compact ordinals 0–27 mapping to these physical
layer IDs:

```text
5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66
```

`mtp_layers.0` is separate and excluded. The
[official pinned index](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/consolidated.safetensors.index.json)
has 60,861 tensors across four shards, with 63,283,851,710 tensor payload
bytes. Metadata and JSON headers were inspected; no tensor weight bytes were
downloaded or executed during adapter development.

Observed transport shapes, verified from explicit HTTP byte ranges covering
only the eight-byte length and JSON header of the official safetensors files:

| Tensor suffix | Stored dtype | Stored shape | Logical shape |
| --- | --- | --- | --- |
| `w1.weight` | U8 | `[4096,384]` | `[4096,768]` |
| `w1.weight_scale` | U8 | `[4096,24]` | One scale per 32 K values |
| `w2.weight` | U8 | `[768,2048]` | `[768,4096]` |
| `w2.weight_scale` | U8 | `[768,128]` | One scale per 32 K values |

Each byte holds two E2M1 values: even K in the low nibble, odd K in the high
nibble. Magnitudes are `0, .5, 1, 1.5, 2, 3, 4, 6`; bit 3 selects the sign.
A UE8M0 scale byte `e` means `2**(e-127)` for 32 consecutive input columns.
**32 is the group size, not a division factor.** Scale 255 is reserved for
NaN and rejected; scale 0 is a valid small positive power of two. There is
no extra global scale. This follows the official
[transport layout](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py)
and [CPU reference conversion](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/tests/quantization/reference_mxfp4.py).

Pinned metadata digests:

```text
params.json: 71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297
index.json:  9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c
```

`_release.py` also pins each complete shard size, LFS SHA256 and JSON-header
SHA256 from the official API and header ranges.

## Local input and integrity

`inspect_model(source)` needs the two local JSON metadata files only. Opening
`Mistral5NanoAdapter(source, dataset=None)` additionally needs all four complete
local shards. On first `weights()` or `source_identity`/`identity` access, the
adapter streams and verifies every shard's SHA256, approximately 59 GiB of
file reads. Subsequent accesses within that adapter check file identity,
size and modification time. Source files are never modified and no persistent
trust cache is created.

The output specification is:

```python
ModelSpec(layers=28, experts=512, width=768, mid=4096,
          top_k=10, roles=("up", "down"))
```

`weights(ExpertSpec(layer, expert))` returns float32 up/down matrices. The
adapter owns `moments(inputs, weights)`: it computes FP32 second moments for
the input and for `max(16*tanh((inputs @ up.T)/16), 0)**2`. Empty routed groups
use identity matrices. This is the quantization objective on reconstructed
inputs and weights. Native teacher BF16 rounding and backend-specific
activation rounding are not claimed to match bit for bit; the
[official routed activation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)
contains its own BF16 rounding point.

## Prepare text calibration windows

In a separate CPython 3.12 environment, using a local UTF-8 file with one
document per line and the original snapshot, run the following from the
source checkout.

```powershell
python -m pip install mistral-common==1.13.1 tiktoken==0.14.0
python scripts/mistral_calibration.py --text fit.txt --tokenizer nano/tekken.json --out windows
```

Preparation checks the pinned Tekken tokenizer and round-trips every document.
It keeps up to 256 original tokens per row, retaining shorter windows without
padding or added special tokens. The manifest hashes the input text and the
length-prefixed token stream. Each window must start with an empty context.
Do not reuse token IDs from another model. Keep evaluation documents separate.

## Collecting real teacher captures

### Local text teacher on ROCm

The checkout includes an experimental text-only teacher. The Pumita wheel
does not depend on PyTorch. Prepare two independent corpora as above, one in
`windows` and another in `heldout`. Keep source documents disjoint and check for
overlap before tokenization. Exact duplicate token windows across the combined
inputs are rejected. Use a fresh output directory for each run.

Run from the checkout using a separate Python 3.12 environment with NumPy,
Pumita on the import path and PyTorch for ROCm (tested with 2.9.1+rocm7.2.1).
The first visible HIP device is used. Then run the sample in the ordinary
Pumita HIP environment with the [native encoder](pumita-build.md) built.

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m scripts.nano_text.capture nano windows capture --heldout heldout --batch 32
# After successful capture, switch to the Pumita HIP environment.
python -m scripts.mistral_sample nano capture build/native/encoders formats/trellis-h64-v1/levels.f32le sample
```

The teacher verifies the pinned source and streams blocks. It retains three
BF16 residual streams for all tokens on the GPU. This uses 18,432 bytes per
token before temporary buffers. Reducing the batch size shrinks temporary
buffers. Reduce the number of documents to shrink the persistent state.
Each corpus needs 87,136 bytes of disk per token for 28 activation and route
pairs, plus file headers and receipts. Record document order and batch size.
Expert projections group tokens within each batch, keeping fit and held-out
batches separate. Pooling tokens across the entire corpus can change BF16
rounding and later routing decisions. Changing batch size, document order
or backend may still change results.

Text attention uses every causal key
for these short windows (at most 256 tokens, sparse top-k 2048). Temporary
right padding is discarded before routing. The shortcut reads the residual
before the mixer. The shared FFN reads the updated residual. The forward pass
includes the shared experts, excludes vision and multi-token prediction, and
captures only the routed expert boundary.

The teacher reconstructs MXFP4 expert weights, uses the checkpoint's BF16
linear weights directly, and computes routing and recurrent accumulation in
FP32. It omits runtime FP8 projection, activation and cache rounding. Routes
can therefore differ from native inference. The next-token check on up to
four fit documents compares the correct labels with shifted labels. It
catches gross failures and cannot establish parity with the official runtime.

Only use a run with `capture/complete.json`. Partial runs may contain individual
layer files. The calibration dataset is `capture/fit`; keep `capture/dev` out
of calibration. The sample writes `sample/stats.json` and compares four fixed
experts with and without calibration at 2.25 bpw. Its cosine and relative L2
are over flattened FP32 expert outputs on held-out routed rows. Missing rows
are reported. These are local diagnostics, not model-level scores.

### External teacher

An alternative is the separately provisioned
[Mistral-maintained inference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
and an ordinary forward pass over representative calibration data. Instrument
the routed MoE boundary so each batch records both:

1. The actual `routed_input` entering the expert bank, **after**
   `routed_expert_down_proj`, shape `[tokens,768]`.
2. The actual top-10 expert IDs returned by that forward pass's router,
   shape `[tokens,10]`, in the same row order.

The official `MistralLatentMoE` calls the expert bank with `routed_input`
and router logits. Its `sigmoid_bias_routing` callback returns selected IDs;
instrument that callback or the equivalent backend routing result. Retain the
physical layer identity while capturing, then map it through
`adapter.physical_layer_ids`. Remove padding rows consistently from inputs
and route IDs. Concatenate batches in token order per layer before writing.
Do not substitute 3072-wide router inputs, post-sum normalized outputs, or
routes recomputed with a different bias/tie rule. The source's latent norm
runs **after** the weighted expert sum, as shown in the
[official routed prologue and forward](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py).

For a streamed run, import the capture bridge from the checkout in a
teacher environment with Pumita and NumPy installed. Use one collector for
all layers. Pass the original input IDs, latent rows and selected IDs in
the same unpadded order. The following illustrates the integration points
in your forward loop. The teacher provides the variables inside the callback.

```python
from pathlib import Path
from pumita.adapters.mistral5_nano import Mistral5NanoAdapter
from scripts.mistral_calibration import Capture

job = Capture(Mistral5NanoAdapter(Path("nano")), Path("windows"), Path("run"),
              implementation=teacher_name, revision=teacher_commit, dtype="bfloat16")
# Feed job.windows to the teacher in order, resetting state between windows.
# In each routed layer, once the actual routing callback returns:
job.record(physical_layer_id, first_window_index, batch_token_ids,
           routed_input.detach().float().cpu().numpy(),
           selected_ids.detach().cpu().numpy())
# After all windows and all 28 layers:
dataset = job.finish()  # run/dataset
```

Each call must contain complete consecutive windows. Each layer has its own
cursor. The bridge rejects reordered IDs, added tokens, duplicate routes
and incomplete passes. It stages both raw streams and the final dataset
until successful publication. Budget about 43 GiB of disk for 262,144 tokens.
Use the resulting `run/dataset` as `--dataset` below.

For an already concatenated layer, the lower-level helper writes arrays obtained from that real forward
pass; it does not generate them:

```python
from pathlib import Path
from pumita.adapters.mistral5_nano import Mistral5NanoAdapter, write_capture

adapter = Mistral5NanoAdapter(Path("MODEL"))
source_identity = adapter.source_identity  # verifies all local source shards

# captured_input and actual_top10_ids come from the SAME teacher forward.
# A BF16 tensor can be exported with .detach().float().cpu().numpy().
write_capture(
    Path("CAPTURES"), layer=0,
    inputs=captured_input, expert_ids=actual_top10_ids,
    source_identity=source_identity,
    teacher={
        "implementation": "mistral/Mistral5-NemoChonk-Preview",
        "revision": "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
        "dtype": "bfloat16",
        "corpus_sha256": calibration_corpus_sha256,
    },
)
```

Each layer uses `layer-NN.inputs.npy`, `layer-NN.ids.npy` and a JSON receipt.
Receipts bind source identity, model revision, compact and physical layer IDs,
capture boundary, provenance, both file hashes and all expert counts. The
helper refuses overwrites. Readers validate finite float32 inputs, integer
ID ranges, duplicate routes, counts and hashes; unseen experts produce an
empty `[0,768]` array. The run identity covers the source and all supplied
capture receipts/payloads. A complete calibration requires all 28 layers, with the same teacher, token count and lowercase calibration corpus SHA256.

The registry factory `open_adapter(source, dataset, inventory=None)` requires
an existing dataset and rejects Qwen inventories. Captures collected from
Qwen or from a different Mistral boundary are incompatible.

## Encode a routed archive

Use the [HIP build](pumita-build.md). Assume the official snapshot is in
`nano` and all teacher captures from the preceding section are in `routes`.

```powershell
pumita inspect nano
pumita calibrate nano --dataset routes --output nano-stats.json
pumita plan nano-stats.json --bpw 2.25
pumita quantize nano --dataset routes --calibration nano-stats.json --encoder-dir build/native/encoders --output nano-experts
pumita verify nano-experts
```

The 28 × 512 routed experts have 2 × 768 × 4096 weights each. Their
90,194,313,216 weights occupy 47,915,728,896 bytes at the published
4.25 bits per weight including scales. H64 needs 25,367,150,592 bytes
(23.625 GiB). Keeping the other tensors unchanged would give
63,283,851,710 − 47,915,728,896 + 25,367,150,592 = **40,735,273,406 bytes**
before container overhead. This is a storage estimate. The expert archive
alone exceeds a 16 GiB GPU. It excludes the other tensors and cannot be
launched with the Qwen4 Caldera export command.

## Evaluate a complete 2.25 bpw text conversion

This checkout-only comparison streams the source model twice. It substitutes
the H64 archive for the routed expert bank on the second pass. Keep the four
original shards, including all non-expert text weights, available. Both passes
use the same eager PyTorch ROCm graph with BF16 projections. Each pass computes
its own routing decisions. This is a quality check, unsuitable for timing a
serving runtime. The archive is not a standalone Caldera model.

The optional development replay requires local data. Supply a fit corpus and
32 control documents prepared from the first 32 records of the local strict
development set. Use the same control set as `--heldout` when capturing with
`--batch 32`. The development folder contains `originals.json` and UTF-8 files
`docs/0000.txt` through `docs/0159.txt`. The other inputs are the pinned test
Parquets for MMLU and ARC-Challenge and the existing 712-question selection
from `experiments/trellis_hip/qwen_task_data.py`. The data and token IDs are
not distributed with the package.

Run from the checkout. The freeze step uses the tokenizer environment with
PyArrow. The second command uses the ROCm teacher environment described above.
Use a fresh output directory.

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m scripts.mistral_eval_inputs nano/tekken.json windows heldout strict mmlu-all-test.parquet arc/test.parquet expanded/inputs.jsonl eval-inputs.json
python -m scripts.nano_text.evaluate nano nano-experts formats/trellis-h64-v1/levels.f32le capture eval-inputs.json eval-output
```

The evaluator verifies the archive and calibration, checks the original
activations and ordered expert IDs on all 32 controls, and compares one up
and one down matrix per layer against the CPU decoder after BF16 rounding.
The first expert selection must match across passes. Later routing changes
are measured. The attention path accepts up to 2048 tokens for the test
prompts, where the sparse indexer still cannot prune any causal keys.

Read `results.json` only after successful exit. The primary text split uses
128 further documents. Perplexity is the exponential of the token-weighted
mean next-token loss, excluding transitions between documents. KL is in nats
from MXFP4 to H64 over the entire vocabulary. Both raw and centered logit
cosines are means over positions. The three zero-shot panels score the best
of four space-prefixed letters in original option order. `details.json`
contains paired results by document and question and route overlap by layer.
Keep this file private alongside the evaluation inputs.

## Scope of verification

CPU fixtures verify the native file layout, nibble order, UE8M0 group scales,
source integrity, capture receipts, empty routes and adapter-owned moments.
Optional HIP tests cover both native matrix shapes and a small synthetic archive.
The optional text evaluator reconstructs the expert matrices for quality checks. Shared experts, hybrid
attention, vision, MTP and latent projections are outside this routed archive.
