# Qwen4 BF16 teacher and circular Trellis

The local Windows run uses the text backbone of Qwen/Qwen4-35B-A3B at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. It reads the Hugging Face
checkpoint directly. All 33 shard digests, tensor headers and the index
are checked. The router fingerprint comes from the previously validated
dense section of the target pack. No STQ expert values enter calibration.

## Offline H64 bank check

From the repository root, run `python -I -B tests/test_qwen_h64_core.py`
with Python 3.12 and NumPy. This uses synthetic inputs and a stand-in for
the HIP encoder. It checks the Python preparation, session checks and
bank layout without model files, a GPU or a sibling llama.cpp checkout.
Real encoded bytes and GPU parity require separate tests.

The BF16 bank encoder and the Caldera build can use the same
[`levels.f32le`](../../formats/trellis-h64-v1/levels.f32le). Pass its
absolute path as `BASALT_H64_TABLE` when configuring Caldera. The 4,096
little-endian float32 values come from `ggml/src/trellis2-table.inc` in
[the original patch](../../results/trellis-amd/trellis2-decode.patch).
Both sides require SHA-256
`ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f`.
The historical GGUF studies still have their own dependencies. Full
reproduction needs the original calibration inputs and teacher. Packaging
still needs the STQ base for sections outside the expert banks.

## Inputs

Use the strict local corpus exported by `qwen_bf16_corpus.py`. It has
1,024 independent calibration windows of 256 tokens each. The 2,048
evaluation windows are development data used in earlier experiments.
Each split cycles equally through English prose, mathematics, code and
Spanish prose. The strict selection replaced four documents from the
old calibration set. Overlap checks include source identity and runs of
32 tokens. The IDs are little-endian int32, with a fresh context per row.
Never copy the three historical Q4 activation traces into this run.

## Run with a verified export

Use [the HIP 7.2.1 build](QWEN_H64_BUILD.md) for the refined encoder.
With the [three pinned corpus files](QWEN_BF16_CORPUS.md) available locally,
run this from the repository root in PowerShell. Use absolute paths on
your own machine. The example uses separate input and output trees.

```powershell
$worker = @(
  '--root', 'D:\models\Qwen4-35B-A3B-BF16',
  '--out', 'D:\work\qwen4',
  '--hip', $env:HIP_PATH, '--encoder-device', '0',
  '--encoder', 'build/trellis-hip/qwen-quality/hip721/refined',
  '--teacher-runtime', 'D:\envs\teacher-packages',
  '--corpus-export', 'D:\data\corpus'
)
python -B experiments/trellis_hip/qwen_bf16_run.py @worker --check-inputs
```

This checks the export and the level table, checks that the specified
teacher directory exists and that the encoder and HIP DLLs are nonempty.
It creates the output directory and uses its worker lock. It does not
load DLLs, import teacher packages, open weights or select a GPU.
For the full run, use the same command without `--check-inputs` in the
AMD PyTorch environment below. Check the physical device first. The runner
checks these dependencies before any `--wait` polling. Keep 70 GiB free for
a fresh run plus space for the final pack. Start only one worker per card.

Without `--corpus-export` the runner still verifies by reconstructing the
historical corpus. Both paths use the same calibration digest. A successful
export check proves byte identity only. It cannot establish the tokenizer
revision or recreate the source text. The export and teacher packages are
external inputs. Changing DLL hashes invalidates bank reuse even when
the rebuilt DLL produces the same symbols.

## Local execution

Run from the repository root with the AMD PyTorch interpreter. The tested
environment has Python 3.12 and PyTorch 2.9.1+rocm7.2.1. Install the
[SDK packages](QWEN_H64_WINDOWS.md) first. In a separate teacher environment
with the Python dependencies installed, pin the AMD wheel with

```powershell
python -m pip install --no-deps --require-hashes -r requirements/h64-teacher721-win.lock
```

This lock covers the AMD wheel only. Use a fresh output directory for
production. The teacher checks the torch build and the loaded HIP DLL
against the selected SDK. Resume requires the same DLL digest and runtime
70253211 in each receipt. The teacher
loads Transformers 5.27.1, tokenizers 0.23.3, huggingface-hub 2.8.0,
safetensors 0.8.0 and kernels 0.19.3 from a separate Python target
directory at `build/qwen4-bf16-full/runtime`. It uses local files only.
The HIP 7.2.1 encoder runs in a separate process with the refined circular
build under `build/trellis-hip/qwen-quality/hip721/refined`. Select the encoder
device using its own SDK device list. On the tested machine the same RX
9070 XT is device 0 in both PyTorch and the tested HIP 7.2.1 runtime.
It was device 1 in the earlier HIP 6.4 SDK. Verify the PCI address before a run.

```powershell
$python = (Get-Command python).Source
& $python -B -m unittest discover -s tests -p "test_qwen_bf16*.py"
& $python -B experiments/trellis_hip/qwen_bf16_corpus.py --verify
& $python -B -u experiments/trellis_hip/qwen_bf16_run.py --hip $env:HIP_PATH --encoder-device 0 --batch 16 --wait
```

The runner holds a Windows file lock. Check the existing worker log
before resuming. `--wait` checks completed files every minute while
the BF16 download is still active. The worker does not manage HF
downloads. Its output directory is `build/qwen4-bf16-full`.

1. First run a four-layer probe on two windows. The probe has its own
   directory, separate from the 262,144-token teacher captures.
2. Stream one official Transformers decoder layer at a time in BF16.
   Preserve all four residual streams between layers. Gather only the
   requested n-gram rows from the 128 mapped source shards at layer 1.
   The hook records the exact inputs and top-eight IDs of the actual
   teacher router. The two alternating residual files allow a restart
   without retaining 40 copies of the hidden states.
3. For each expert, compute input and post-SwiGLU moments from its
   own routed samples. The encoder uses adaptive damping, block
   scoring, circular Viterbi and scale refinement. An unvisited expert
   gets the identity prior and appears in the receipt. Each complete
   layer has 256 experts and occupies 226,492,416 bytes.
4. Only after verifying all layers, use `banks/manifest.json` with
   the fork's `tools/convert/trellis_h64.py` and the verified full STQ
   base. This replaces only the routed experts. The shared experts,
   embeddings, n-gram table, attention, head and other retained sections
   come from the base. The 2.25-bit rate applies only to routed weights.

The two-layer synthetic parity test compares router inputs, expert IDs and
the final hidden states against an ordinary Transformers forward. It does
not measure model quality. Teacher capture, actual encoding, pack loading,
generation and paired metrics must each be established independently.

## Paired development comparison

The BF16 reference uses an independent pass through the development
windows. After releasing the encoder's GPU lock, run
`qwen_bf16_reference.py` in the same teacher environment as
`qwen_bf16_forward.py`. It caches only two alternating residuals and
the final BF16 output of the hyper-connection mixer. Use
`--rows FILE --start N --count 16` to project a small range with
`lm_head.weight`. Input IDs are never sampled from either model.

Use the native Caldera quality interface with `score=128 score_top=0`
on the same windows. Each row scores the next token, giving 127 targets
per window and 260,096 targets across 2,048 windows. The binary format
is a little-endian int64 source position, int32 target and 248,320
FP32 log probabilities. Compare matching chunks with
`qwen_bf16_metrics.compare`. It checks alignment and normalization and
computes full-vocabulary KL from the reference to the candidate in
FP64. Aggregate negative log likelihood over positions before computing
perplexity. Keep per-window statistics for paired comparisons. These
are development measurements. The BF16 path uses PyTorch and both
quantized paths use Caldera, so comparisons to BF16 include runtime
numerics and changes to weights outside the routed bank.
