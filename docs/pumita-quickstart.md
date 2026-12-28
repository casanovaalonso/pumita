# Quantize routed experts

This tutorial uses SwiGLU experts with gate, up and down projections.
The [Nano adapter](pumita-mistral5-nano.md) demonstrates a two-projection model.
Start with the small example below to see the inputs,
storage budget and encoded bytes before working with a real checkpoint.

## Plan on CPU

From this checkout with Python 3.12, create an isolated environment. The
example needs only NumPy. After activation the commands work outside the
repository. A Windows kit user can instead follow [first run](pumita-windows.md).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

Use a new working directory. Weights and routing captures can live separately.

```powershell
pumita example demo --dataset captures
pumita inspect demo
pumita calibrate demo --dataset captures --output stats.json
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
`encoders` directory. In the demo workspace, point `--encoder-dir` at those libraries. The relative
path here assumes you created the example at the root of the source checkout:

```powershell
pumita quantize demo --dataset captures --calibration stats.json --bpw 2.75 --encoder-dir build/encoders --output demo-out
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

For a real model, follow [Qwen4 BF16 inputs, capture and export](pumita-qwen4.md).
The converter needs the companion fork and the pinned STQ3 base. Keep the
[publication receipts](pumita-provenance.md). A new export must be tested separately.

You can [register a local 2.75 export](pumita-windows.md#use-your-own-qwen4-275-export)
with `install local --file PATH --sha256 HEX`. For that model, use
`verify --mode integrity` or `verify --mode load`. The five-request regression
and benchmark require an official pack. `verify demo-out` checks only the raw archive.
