# Reproducible CPU adapter examples

Run the examples from the repository root with Python 3.12 and the project's
NumPy dependency installed:

```console
python -m unittest discover -s tests -p test_pumita_adapter_examples.py -v
```

For a source checkout that has not been installed, set `PYTHONPATH` to `src`
first (`$env:PYTHONPATH = 'src'` in PowerShell, or `export PYTHONPATH=src` in
a POSIX shell). The tests create and clean up their own temporary files. They
need neither a model download nor a GPU.

The examples reuse the existing test fixtures and call the real adapter and
pipeline APIs. Each example inspects the source, reads an expert's matrices,
checks routed counts, writes and reloads calibration, computes a uniform H64
precision plan, writes an experimental export, verifies its receipts and
matrix hashes, and resumes it. A deliberate interruption demonstrates recovery;
a second resume verifies that completed experts are not encoded again.

| Example | Synthetic source | Capture and geometry |
| --- | --- | --- |
| Qwen4 | Tiny BF16 safetensors, index, config and verified inventory | One layer, nine experts, three tokens, top-8 routes; gate/up/down. |
| Mistral 5 Nano | Tiny native MXFP4 safetensors, index and params | Two layers, three experts, three tokens per layer, top-2 routes; up/down. The test writes captures for both layers. |

The fixtures temporarily substitute smaller dimensions and source pins inside
the test process; they do not alter product geometry or verify the official
checkpoints. The Nano fixture supplies synthetic teacher inputs and routes,
not captures produced by a real teacher. Its native source is already MXFP4,
so this exercise does not recover original BF16 weights.

`DeterministicCPUEncoder` is an explicitly identified test double. It emits
correctly sized blocks with valid nonzero scales, independent of the model
weights and moments. Its output is not a meaningful quantization, a GPU or HIP
test, a quality benchmark, or a publishable artifact. The examples demonstrate
adapter and pipeline integration, including receipt integrity and recovery;
they do not establish numerical fidelity, model inference, performance, or
publication provenance.

## Implement a compatible adapter

1. Map compact layer ordinals and original expert IDs to the checkpoint. Define
   the geometry, role order and top-k using [the adapter contract](pumita-architecture.md).
2. Keep the teacher separate. Supply routed rows, counts and second moments in
   projection order. Bind both weights and capture receipts to the adapter identity.
3. For an existing array layout, start with [NPZ inputs](pumita-architecture.md#array-interchange).
   For a new on-disk format, add a unique metadata marker, `inspect_model` and
   `open_adapter` in the reader registry. Include the module in the installed wheel.
4. Use [the two fixtures](../tests/test_pumita_adapter_examples.py) as templates.
   Check empty experts, invalid shapes, interrupted writes, resume and changed inputs.
   Run the [wheel checks](pumita-validation.md) away from the checkout.
5. Prove numerical fidelity on the intended hardware before claiming model support.
   A new runtime format requires its own reader and export checks.
