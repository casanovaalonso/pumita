# Joint gate, up and down compensation on Ember 2B

Start from the [RCO checkpoint](ember-rco.md). Keep all 248 Q4_0 and
488 Trellis assignments, the original 4-bit Engram tables and every code
unchanged. This experiment fits existing projection scales across all
23 routed blocks. It produces a separate checkpoint in the same format.

## Objective

For each expert, learn a gain vector per projection output. In Ember's
input-first matrix convention the forward pass is

~~~text
g = (x @ W_gate) * a_gate
u = (x @ W_up)   * a_up
y = ((silu(g) * u) @ W_down) * a_down
~~~

Each multiplier starts at one. Gate scaling occurs **before** SiLU.
Combine the four active experts using the student router at each layer.
Minimize mean forward KL from the original FP32 teacher to the student
over all positions, backpropagating through the whole student in one
pass. Gradients include interactions between the projections, routed
outputs and later layers. The selected top-k indices are discrete. Autograd
differentiates the selected branch and its continuous routing weights.
There is no gradient through a switch of expert identity.

This adapts the scale fitting in [Qwen3's joint experiment](../../tools/quant_amd/joint.py).
That experiment also considered new codes and local reconstruction loss.
Here, the optimization uses end-to-end distillation and 1,507,328 gains
(736 experts times 2,048 outputs). There is no Fisher approximation,
null-space constraint or discrete code search in this experiment.

### Controls and budget

1. Reload the original RCO checkpoint without training.
2. Fit down alone, zeroing gate and up gradients on every optimizer step.
3. Fit gate, up and down together from the same RCO checkpoint.

Both fits use the same frozen FP32 teacher and 8,640 calibration crops
from RCO (276,480 positions). Use 480 batches of 18 crops of length 32.
Adam uses epsilon 1e-10 and a cosine learning rate from 0.003 to 0.0003.
Clamp gains to [0.8, 1.2] after each step. Export the final step only.
The joint arm has more trainable parameters than the down control.
The control measures the benefit of allowing both extra projections to
move. It does not isolate a causal contribution from each interaction.

### Packing and checks

Each output channel corresponds to one packed row. Multiplying its scales
by a scalar multiplies the decoded row by that scalar in exact arithmetic,
including the linear inverse Hadamard transform for Trellis. Fitting uses
FP32 gains. Export rounds each product once to FP16. Only the first two
bytes of each 18-byte routed block can change. Q4_0 scales can be signed
or zero. Trellis requires strictly positive scales.

The exporter copies the original header verbatim, so its RCO digest still
identifies the allocation. Use the separate fit record and output SHA-256
to identify the compensated file. The comparator reconstructs every rounded
scale from the saved gains and verifies all remaining bytes. It then
reloads all three packed checkpoints and scores the same 512 development
windows with original Ember attention and live routing. This checks the
actual exported weights including rounding. The Hugging Face runner pins
the public RCO hash and intentionally rejects these experimental files.

## Reproduction

Follow the [RCO setup](ember-rco.md#local-replay) with the original
source, tokenizer windows and FP32 shards under build/ember-2b. Use the
exact published RCO file and the matching teacher.json and hidden.npy
under build/ember-2b/rco01. If needed, regenerate the teacher directory
with ember_rco_teacher.py using the same pinned hardware and software.
The teacher binding checks the sample and hidden-state hashes. Use fresh
output directories and run these commands sequentially.

~~~powershell
$py = ".venv-agent/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
$env:PYTHONPATH = ".;tools;tests/reference"
$root = "build/ember-2b"
& $py -B -m unittest discover -s tests -p "test_ember_joint*.py"
& $py -B -u tests/reference/ember_joint.py "$root/joint-replay" joint
& $py -B -u tests/reference/ember_joint.py "$root/down-replay" down
& $py -B -u tests/reference/ember_joint_compare.py "$root/Ember-2B-LDLQ-rco.safetensors" "$root/joint-replay/Ember-2B-RCO-joint.safetensors" "$root/joint-replay/dev.json" "$root/down-replay/Ember-2B-RCO-down.safetensors"
~~~

The fit trace columns are KL in nats, then gradient norms for gate, up
and down. The development trace records mean negative log likelihood
and forward KL per window. These are exploratory development measurements
on a reused split. Neither task accuracy nor throughput follows from KL.

## Development results on December 23, 2026

[Per-window scores, fit traces and hashes](../../results/trellis-amd/ember-joint-dev.json)
cover 65,024 predictions in 512 windows. Each compressed file is
1,068,075,203 bytes. Lower scores are better.

| Checkpoint | Perplexity | KL from FP32 (nats) | Fit seconds |
| --- | ---: | ---: | ---: |
| FP32 teacher | 14.89053 | 0 | — |
| RCO | 15.25200 | 0.028304 | — |
| RCO + down | 15.18629 | 0.022741 | 326.29 |
| RCO + gate, up and down | 15.18035 | 0.022025 | 325.89 |

Joint fitting reduced KL by 22.19% against RCO and 3.15% against down
alone. It lowered KL in 508 and 343 windows respectively. Perplexity
fell by 0.47% and 0.039% respectively, with lower mean token loss in
320 and 269 windows. Most of the gain was already available from down.
Both fits reported 10,779,125,760 peak allocated GPU bytes. The timing
difference in one run does not establish a speed advantage. No downstream
task benchmark was repeated for these experimental weights.
