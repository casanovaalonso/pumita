# Pumita MoE architecture

Pumita separates model access, calibration, precision allocation, matrix encoding
and runtime export. The reusable library lives in [`src/pumita`](../src/pumita).
Importing its adapters, policies or quantizers does not load a GPU library, run a
model, collect activations or download weights. Actual encoding uses the HIP
backend; CPU decoding and planning are available independently.

## Geometry and adapter contract

`ModelSpec(layers, experts, width, mid, top_k, roles)` describes one set of routed layers.
The five dimensions are positive integers with `top_k <= experts`. `width` and
`mid` are multiples of 64, at most 16,384. Every layer uses the same geometry.
`ExpertSpec(layer, expert)` uses a compact routed-layer ordinal and the original expert ID.
The adapter maps ordinals to physical layers. The default `roles` tuple is
`("gate", "up", "down")`. A two-projection adapter uses `("up", "down")`.

An adapter implements the protocol in [`core.py`](../src/pumita/core.py):

| Member | Required meaning |
| --- | --- |
| `spec` | The geometry above. |
| `identity` | Stable content identity for the weights and calibration captures. |
| `counts(layer)` | One integer route count per expert, in original expert order. |
| `weights(key)` | Matrices in role order. Down is `[width,mid]`, the others are `[mid,width]`. |
| `moments(x, weights)` | Return one unnormalized FP32 input second moment per projection, in role order. |
| `activations(key)` | The routed input rows `[count,width]` for that expert. |

The pipeline converts weights and routed inputs to finite FP32 arrays and checks
their shapes. A new model family can implement this interface without importing
the Qwen adapter or Caldera. Register a metadata filename and bundled module in
[`adapters/__init__.py`](../src/pumita/adapters/__init__.py), expose
`inspect_model(source)` and `open_adapter(source, dataset, inventory)`, and include
the package in the wheel. The adapter owns tensor layout, activation and the
teacher capture boundary. See [Mistral 5 Nano](pumita-mistral5-nano.md) for a
two-projection implementation and the [two CPU examples](pumita-adapter-examples.md)
for an interruption and recovery with both adapters. Layer sizes must be homogeneous across routed layers.
Router logits, routing decisions, attention, shared experts and other dense
weights are supplied by the source model/runtime and are not changed here.

## Array interchange

`ArrayAdapter(source, dataset)` reads an architecture-independent local directory:

```text
source/moe.json                         # format=pumita-arrays-v1, spec={...}
source/layer-0/expert-0.npz              # gate, up, down arrays
source/layer-0/expert-1.npz
dataset/routes-0.npz                    # inputs and ids arrays
```

Repeat the weight files for every layer/expert and the route files for every
layer. `inputs` is finite FP32 `[tokens,width]`; integer `ids` is
`[tokens,top_k]`, contains valid expert IDs and has no duplicates within a token.
The adapter derives counts and gathers the corresponding input rows. Source and
dataset may be the same directory. NPZ loading disables pickle. Keep all input
files immutable for the lifetime of an adapter and a quantization job.

To keep the synthetic weights separate from their teacher data, use two
new directories. The installed wheel check runs these commands offline.

```powershell
pumita example example --dataset example-captures
pumita inspect example
pumita calibrate example --dataset example-captures --output stats.json
pumita plan stats.json --bpw 2.75 --policy mixed-expert
```

An external SwiGLU teacher can call
`pumita.adapters.arrays.write_routes(dataset, spec, layer, inputs, ids)` with
a dataset path and one layer from a single forward pass. This validates both
arrays and publishes the completed NPZ without replacing an existing layer.
The array format is experimental. Use the Qwen4 BF16 capture reader or Nano's
`write_capture` for their native formats. Capture generation stays outside the
quantization job. Calibration uses the smaller `RoutingSource` interface
(`spec`, `identity`, `counts`). The encoder receives only matrices, second
moments, counts and codec choices.

## Calibration and encoding

`calibrate(adapter, output)` writes a versioned receipt containing the model spec,
source identity and per-layer counts. Each count fits uint32. Each layer's sum
must be a positive multiple of `top_k`, and no expert count may exceed the
inferred token count. An individual expert may have no routes.

The counts select precision; the activation second moments guide H64 rounding.
For each SwiGLU expert, `moments(X, gate, up)` computes unnormalized FP32 sums:

```text
G = X.T @ X
V = X @ gate.T
H = SiLU(V) * (X @ up.T)
G_down = H.T @ H
```

The teacher calculation clips the sigmoid exponent input to `[-80,80]`. Gate and
up use `G`; down uses `G_down`. Zero-route experts use identity moments. Moments
are computed during quantization, rather than stored in the calibration receipt.
The default batch contains one expert. `--batch-size 16` groups experts with the
same codecs within each layer. When two consecutive H64 projections share the
same Gram object, their rows can reuse one factorization. Output order always
follows the router. Memory for the moments scales with the batch size and the
square of the projection input width. Keep the same batch size when resuming.

`HipQuantizer` normalizes H64 moments on device and uses adaptive ridge
`min(1, columns/count)`, then the LDLQ/circular-trellis encoder with the supplied
4,096-level FP32LE table. H64 uses its signed/interleaved Hadamard basis. Q4 uses
the original unrotated weights and ignores the validated moment matrix: each
64-weight block stores a positive FP16 scale and 32 bytes of signed codes biased
by eight. The Q4 reference chooses the scale from `max(-min/8, max/7)`, rounds it
to FP16, and rounds/clips scaled weights to `[-8,7]`.

The codec definitions in [quantizers](../src/pumita/quantizers/_codecs.py)
bind block sizes, encoder library names and ABI checks. Both the planner and
the writer derive raw payload sizes from `matrix_bytes`. The Q4 header belongs
to the exported container. A mixed plan selects a codec per projection.
Device DLLs load lazily. The quantizer/workspaces belong to their creating thread
and must be closed. The supported production backend is Windows HIP; the current
setup pins HIP 7.2.1. CPU reference decoding does not constitute a CPU H64 encoder.

## Precision policies and storage budgets

`plan_precision(spec, counts, QuantizationConfig(...))` returns a `PrecisionPlan`.
`plan.codecs(ExpertSpec(...))` returns codecs in `spec.roles` order. Its `as_dict()` contains
every decision, quotas, requested and achieved precision, payload bytes, Q4 header
bytes and total expert bytes. Planning accepts nonnegative integer counts,
including an all-zero layer; calibration imposes the stronger route constraints.

| Policy | Allocation |
| --- | --- |
| `uniform` | H64 throughout; requires a 2.25 bpw target. |
| `mixed-down` | Upgrade only down projections; target range 2.25 through `2.25 + 2/len(roles)` bpw. |
| `mixed-expert` | Three tiers: H64 throughout; Q4 down only; Q4 throughout. Target range 2.25–4.25 bpw. |
| `explicit` | A complete `"layer:expert"` codec map in role order. Each codec is `h64` or `q4`. |

Mixed policies rank experts independently in each layer by descending count,
breaking ties by ascending expert ID. All layers share quotas. If `P` experts
receive Q4 down and the first `F` upgrade all `R` roles, then `P + (R-1)F` matrices
per layer are upgraded, with `0 <= F <= P <= experts`. `mixed-down` fixes `F=0`.
`mixed-expert` first chooses the closest representable upgraded-matrix count, then
the feasible `F` nearest `(P + (R-1)F)/(R+3)`. This gives `P=4F` where capacity permits.
Ties choose fewer upgraded matrices, then fewer full upgrades. Counts are a
frequency proxy; they do not prove which allocation maximizes model quality.

H64 stores 18 bytes per 64 weights: **2.25 payload bpw**. Q4 stores 34:
**4.25 payload bpw**. For one matrix of `width * mid` weights, replacing H64 by
Q4 adds `width * mid / 4` payload bytes and a **16-byte role header**. Policy
rounding uses the nominal payload target, then reports the headers exactly.
An arbitrary target can therefore differ from both the achievable payload bpw
and the final storage bpw. Explicit decisions are authoritative; their `bpw`
argument provides reporting context rather than forcing those decisions to fit.

For example, a complete two-expert explicit map is:

```python
QuantizationConfig(policy="explicit", explicit={
    "0:0": ["h64", "h64", "h64"],
    "0:1": ["h64", "h64", "q4"],
})
```

The manifest binds the table hash to the actual in-memory 4096-entry codebook.
A Qwen4 run additionally records the router fingerprint. The Caldera converter
rejects a conflicting codebook, router order or unsafe scale. The run receipt
includes the NumPy version, since host matrix operations affect calibration.

The generic library permits all H64/Q4 projection combinations in an
explicit map. The Caldera bridge supports only the three tiers above and its
specific Qwen4 geometry; unsupported combinations must fail export.

## Qwen4 example and verified accounting

The supplied Qwen adapter validates the pinned BF16 model configuration and
inventory, preserving its 40 layers, 256 experts, width 2,048, intermediate width
512 and top-k 8. Existing BF16 teacher captures are a separate required input:

```python
from pathlib import Path
from pumita.adapters.qwen4 import Qwen4Adapter
from pumita.calibration import calibrate
from pumita.core import QuantizationConfig
from pumita.policies import plan_precision

adapter = Qwen4Adapter(Path("bf16"), Path("inventory.json"), Path("captures"))
stats = calibrate(adapter, Path("calibration.json"))
plan = plan_precision(adapter.spec, stats.counts,
                      QuantizationConfig(policy="mixed-expert", bpw=2.75))
```

The 2.75 target selects `P=128`, `F=32` per layer: the most frequent 32 experts
use Q4 throughout, the next 96 use Q4 down, and the remaining 128 use H64.
An H64 matrix is 294,912 bytes; Q4 is 557,056 payload bytes plus its 16-byte header.

| Quantity | Bytes / bpw |
| --- | ---: |
| Uniform H64 expert payload | 9,059,696,640 bytes |
| Mixed 2.75 expert payload | 11,072,962,560 bytes |
| Mixed Q4 role headers | 122,880 bytes |
| Mixed expert storage | **11,073,085,440 bytes** |
| Mixed payload / storage bpw | **2.75 / 2.750030517578125** |

[`test_pumita_policies.py`](../tests/test_pumita_policies.py) verifies this
accounting and allocation without weights or a GPU. It verifies the policy,
not fresh model quality or fresh encoder byte parity with published banks.

## Output and runtime boundary

`quantize` writes a `pumita-moe-v1` manifest, raw per-role matrix files and
per-expert receipts. It fingerprints calibration, configuration, precision and
the caller-supplied encoder identity; resuming verifies receipts, sizes and
hashes. The caller must bind the actual encoder and table to that identity.
`verify_export` checks the materialized matrix files against the manifest.

Raw `.bin` files and `quantizers.matrix_bytes` **exclude Q4 role headers**.
`PrecisionPlan.expert_bytes` budgets them for runtime packaging. Neither quantity
includes shared codec tables, dense tensors, metadata, alignment or runtime
workspace, so neither is a total model-file or VRAM estimate.

The optional `pumita.exporters.caldera.export` invokes the companion checkout's
converter with a compatible base `.basalt` pack and codebook. That converter
validates its own geometry/tier constraints and supplies dense tensors and
tokenizer from the base. The generic library does not implement full-model
inference or establish support for arbitrary MoE architectures in Caldera.
