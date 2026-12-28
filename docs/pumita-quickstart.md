# Quantize routed experts

Pumita accepts MoE layers whose experts apply a SwiGLU gate, up projection
and down projection. Start with the small example below to see the inputs,
storage budget and encoded bytes before working with a real checkpoint.

## Plan on CPU

From this checkout with Python 3.12, create an isolated environment. The
example needs only NumPy. After activation the commands work outside the
repository. A Windows kit user can instead follow [first run](pumita-windows.md).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
pumita example demo
pumita inspect demo
pumita calibrate demo --output stats.json
pumita plan stats.json --bpw 2.75
```

The example has two layers of four experts. Each token visits two experts.
Each expert has three 256 × 128 projections, counting the transposed down
shape. At 2.75 nominal bits per weight the plan uses 18 H64 matrices and
six Q4 matrices. The raw payload is 270,336 bytes. Six 16-byte Q4 role
headers bring the projected Caldera size to **270,432 bytes** for the experts.
The toy geometry is deliberately different from a deployable Qwen4 pack.

`calibrate` validates captured activations and top-k routes and records counts
and input identity. Compute-intensive second moments are formed one expert
at a time during encoding. Raw text is not an activation capture.

## Encode on Radeon

Build the [HIP 7.2.1 libraries](pumita-build.md) once, or use the kit's
`encoders` directory. From a configured shell in the source checkout:

```powershell
pumita quantize demo --calibration stats.json --bpw 2.75 --encoder-dir build/encoders --output demo-out
pumita verify demo-out
```

Expect a run receipt, one directory per expert and a final manifest.
An interruption leaves completed experts reusable. Resume with the same
inputs and arguments. The reader checks the decisions, dimensions, sizes,
file identities and hashes. Use a different directory after changing inputs,
encoder DLLs, table or policy. This integrity check does not evaluate quality.

For a fixed per-projection allocation pass `--explicit choices.json` to both
`plan` and `quantize`. The [architecture reference](pumita-architecture.md)
defines the map, the other policies and the NPZ interchange for new adapters.

## Qwen4 and Caldera

First [prepare the verified shard inventory and BF16 teacher captures](pumita-qwen4.md).
The following paths are placeholders for those local inputs. Captures and
the original BF16 checkpoint are not distributed in this repository.

```powershell
pumita inspect MODEL
pumita calibrate MODEL --publishable --inventory RUN/inventory.json --dataset RUN/capture --output qwen-stats.json
pumita plan qwen-stats.json --bpw 2.75
pumita quantize MODEL --publishable --inventory RUN/inventory.json --dataset RUN/capture --calibration qwen-stats.json --bpw 2.75 --encoder-dir build/encoders --output banks
pumita verify banks
pumita export banks --caldera ../caldera --base models/base.basalt --output models/new.basalt
```

The exporter needs the companion fork containing `tools/convert/pumita_moe.py`
and the pinned STQ3 base for its dense weights, tokenizer and router.
See [publication receipts and historical exports](pumita-provenance.md). The converter checks
the codebook and the Qwen4 adapter's router hash. Per-layer geometry and
precision tiers must be supported by this reader. The output must be new.
Run custom packs with Caldera directly. The registered `install` and `verify`
model commands are reserved for the two published, hash-pinned packs.
