# Qwen4 BF16 inputs

`pumita.adapters.qwen4.Qwen4Adapter` reads the pinned Qwen4-35B-A3B BF16
snapshot, revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`. Its geometry is
40 layers, 256 experts, hidden width 2048, expert intermediate width 512 and
top-eight routing. `inspect_model(source)` checks these values in the actual
`config.json`. This adapter does not infer a model from its directory name.

Supply these local inputs:

1. The complete Hugging Face snapshot directory, including `config.json`,
   `model.safetensors.index.json`, all 33 BF16 shards and the original
   `.cache/huggingface/download/*.metadata` revision/ETag records.
2. The inventory produced by the existing verifier. Cached shard identities,
   index mappings, shapes, payload sizes and the pinned router digest are
   revalidated when the adapter opens the source. Relocating or replacing
   snapshot files requires refreshing this local inventory.
3. For calibration, an existing BF16 teacher capture directory with matching
   `layer-NN.json`, `layer-NN.bf16` and `layer-NN.ids` files. The original full
   calibration has 262144 tokens per layer. Receipts bind each capture to the
   pinned revision, model index, fit corpus and the two payload digests.

The adapter exposes float32 `gate[mid,width]`, `up[mid,width]` and
`down[width,mid]` matrices. Activations are the teacher's router inputs for each
expert in token order. An unseen expert produces an empty `[0,width]` array;
`counts(layer)` includes every expert. Captures may cover a subset of layers,
but calibration covering the whole model needs every layer.

The `identity` fingerprint binds model content and all supplied capture
receipts, after hashing and validating the capture payloads. Its first access
can read roughly 40 GiB for the complete capture set. It is independent of
snapshot paths and file timestamps. Later accesses check for file changes.

The source checkout retains the original teacher calibration pipeline. For
an already downloaded snapshot, the preparatory commands are:

```powershell
python experiments/trellis_hip/qwen_bf16_shards.py --root MODEL --out RUN/inventory.json
python experiments/trellis_hip/qwen_bf16_corpus.py --verify-export --out RUN/corpus
python experiments/trellis_hip/qwen_bf16_forward.py --root MODEL --out RUN --stop 40 --batch 16
```

`qwen_bf16_corpus.py --verify-export` requires the existing pinned corpus export;
it does not fetch it. To reconstruct that export from the historical local
inputs, use `--source-build HISTORICAL_BUILD --out RUN/corpus` on a new output
directory; later `--verify --source-build HISTORICAL_BUILD` checks reconstruction.
The teacher command requires its separately provisioned
PyTorch/Transformers Qwen4 runtime, the supported GPU and exclusive device
access. It writes `RUN/capture`. These commands describe the existing process;
constructing an adapter or installing a wheel does not run them. The combined
`qwen_bf16_run.py` worker also encodes banks and requires its HIP configuration;
use the standalone teacher command when only captures are needed.

```python
from pathlib import Path
from pumita.adapters.qwen4 import Qwen4Adapter
from pumita.core import ExpertSpec

adapter = Qwen4Adapter(Path("MODEL"), Path("RUN/inventory.json"), Path("RUN/capture"))
gate, up, down = adapter.weights(ExpertSpec(layer=0, expert=0))
inputs = adapter.activations(ExpertSpec(layer=0, expert=0))
```

## Quantize and export

Use a fresh output directory for each configuration. With the verified
snapshot and captures above, the following commands reproduce the 2.75
precision policy. This example batches 16 experts on the 16 GiB Radeon.

```powershell
$inputs = @("MODEL", "--inventory", "RUN/inventory.json", "--dataset", "RUN/capture")
pumita calibrate @inputs --publishable --output RUN/stats.json
pumita plan RUN/stats.json --bpw 2.75
pumita quantize @inputs --publishable --calibration RUN/stats.json --bpw 2.75 --batch-size 16 --encoder-dir build/native/encoders --output RUN/banks
pumita verify RUN/banks
pumita export RUN/banks --caldera ../caldera --base BASE.basalt --output RUN/qwen4.basalt
```

The [publication checks](pumita-provenance.md) require the pinned STQ3 base,
which supplies the dense weights, tokenizer and router.
The routed weights come from BF16. Keep the base through export. Check the
model using identical teacher scores and corpus windows before local use.
See [local registration](pumita-windows.md#use-your-own-qwen4-275-export).

The installed wheel includes the shared BF16 readers and needs no Caldera,
legacy experiment modules, PyTorch or Transformers to read existing inputs.
