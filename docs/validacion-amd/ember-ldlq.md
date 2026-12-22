# Ember 2B full-checkpoint LDLQ experiment

This research checkpoint uses Ember's PyTorch implementation on ROCm for
forward passes and the AMD Vulkan Trellis encoder. See the [Engram
experiment](ember-engram.md) for the frozen model, software and corpus setup.
The model is decoded to FP32 before inference. Compressed file sizes do not
measure inference VRAM or speed.

## Policy and controls

- Both Engram tables use the previous uniform 4-bit row codec, including
  FP16 minimum and step, plus the same one-bit row mask.
- The 23 MoE blocks have 32 routed experts each. The 736 decisions cover
  all three projections of an expert together. Each low-rate candidate uses
  LDLQ with a separate calibration Gram per expert for its input and its
  post-SwiGLU activations. Gate and up share their input Gram. Symmetrize
  the FP32 second moment after checking relative skew and apply a fixed
  ridge of 5% of its mean diagonal in the rotated basis.
- Treat a Q4_0 expert as one promotion from 2.25 to 4.50 payload bits per
  weight. With equal expert dimensions, 248 upgrades fit a 3.01 bpw ceiling.
  Rank by estimated error reduction across all layers. Only positive
  reductions qualify. For each routed input, compute the original and
  candidate outputs using all three matrices, multiply their difference
  by the original normalized router weight, and sum squared norms.
  The proxy omits interference across experts and changes in later routing.
  Actual model evaluation recomputes routes at each layer.
- Compare uniform LDLQ and one equally sized random promotion set
  (NumPy default_rng, seed 20261222). Both controls use identical bytes
  for every non-routed tensor. The high-precision expert uses plain Q4_0.
- The 270 remaining aligned linear/embedding weight matrices, including
  shared FFNs, dense FFN, attention, embeddings and language head, use Q8_0.
  Keep the 341 remaining tensors in their source formats, including routers,
  biases, normalizations, convolutions and indexing buffers.

## Data

Select one of each eight consecutive windows from Ember's historical fit
pool using NumPy default_rng(20261222). The teacher supplies 2,048 windows
of 128 tokens for LDLQ, or 24,117,248 assignments including the four active
experts across 23 layers. The importance subset retains every eighth token
with offset equal to batch index modulo eight (16 windows per batch).
These 32,768 positions belong to calibration. The 512 development windows
provide 65,024 next-token targets, as in the table-only experiment.
Measure perplexity from the mean NLL and forward KL from the original FP32
distribution in nats. The teacher cache stores final hidden states and
reapplies the original FP32 language head.

## Local replay

Start with the input files and windows from the Engram experiment. Use the
sibling llama.cpp checkout with the Trellis level table and the Release
nano_vulkan DLL. The scripts use new output paths and retain candidate
checkpoints to support restarts.

~~~powershell
$env:PYTHONPATH = ".;tools;tests/reference"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".venv-agent/Scripts/python.exe"
$work = "build/ember-2b/replay"
$model = "build/ember-2b/replay.safetensors"
& $py -B tests/reference/ember_capture.py $work
& $py -B tests/reference/ember_candidates.py $work
& $py -B tests/reference/ember_packed.py $work $model
& $py -B tests/reference/ember_compare.py $work $model build/ember-2b/replay.json
~~~

The custom safetensors payload uses the format tag ember-ldlq-v1. The
original tensor names are retained except that routed tensors append a
zero-based expert ID. The global promotion ID is 32 times (block index
minus one) plus expert ID. Each expert matrix is transposed before packing
because Ember stores input channels first. The reader reverses that step.
Use ember_packed.read_model with the pinned config, index, Ember code and
Trellis table. The packed reader does not load the original weight shards.
Comparative scoring also requires the FP32 checkpoint and candidate library.
This format is not supported by llama.cpp or the standard Transformers loader.

## Development measurements on RX 9070 XT

[Window-level scores, allocation, calibration errors and hashes](../../results/trellis-amd/ember-full-dev.json)

| Checkpoint | Routed payload bpw | PPL | KL from FP32 (nats) |
|---|---:|---:|---:|
| Original FP32 | 32 | 14.89052 | 0 |
| Uniform LDLQ | 2.25000 | 16.11596 | 0.085632 |
| Random mixed | 3.00815 | 15.58004 | 0.051107 |
| Importance mixed | 3.00815 | 15.42999 | 0.041795 |

At matched payload size, importance selection lowered KL by 18.22% versus
one random allocation and won 473 of 512 paired windows on KL and 333 on
NLL. Against uniform LDLQ it lowered KL by 51.19% with a larger budget.
PPL increased 3.62% over FP32. These are development results with one
random seed. They do not measure other models, long context or task accuracy.

The importance checkpoint occupies 1,068,075,099 bytes including its
safetensors header. Its SHA-256 is
24441d20d014c27b96526a207000155d659bb9c56be66a9b85dba495cb11c3cf.
The other two variants were reconstructed by substituting expert tensors.
All 1,464 low-rate projections in the file matched the candidates byte for
byte. Both packed tables matched the preceding uniform 4-bit experiment.
The replayed FP32 PPL differs from that run by about 0.000003.
Capture took 185 s, candidate construction 251 s and scoring including
reloads about 248 s. Temporary capture arrays require about 7 GB and can
be discarded after all candidates are verified.
