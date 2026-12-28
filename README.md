# Pumita · MoE quantization for AMD Radeon

## Start a conversation on Windows

Extract a trusted **development kit** to a writable folder. Open PowerShell
7.3+ beside `setup.ps1`. Replace the sample path with your HIP SDK directory.
The kit needs Windows 11 x64, CPython 3.12 x64 and ROCm/HIP SDK 7.2.1.
The reference machine has a Radeon RX 9070 XT (16 GiB) and 32 GiB of RAM.

```powershell
./setup.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1'
./pumita.cmd doctor
./pumita.cmd models
```

Choose [a pack](docs/pumita-models.md) before downloading. For the smaller one:

```powershell
./pumita.cmd install qwen4:2.25
./pumita.cmd verify
./pumita.cmd chat
```

Wait for the local web UI. Send a message, then a follow-up. Stop the
server with Ctrl+C. After a restart, open the same folder and run
`./pumita.cmd chat`. The tested starting profile uses 1,024 positions.
Real conversations after reboot still need release validation.
For an occupied port, a disconnected tab or SDK selection, follow the
[Windows kit guide](docs/pumita-windows.md).

The kit includes the Caldera H64 reader, Python wheel and HIP encoders.
Weights are separate. A source checkout contains the [build instructions](docs/pumita-build.md).
This alpha has no signed public Windows release.

## Choose a task

| Goal | Start here |
| --- | --- |
| Install, resume a download or use an existing file offline | [Windows kit](docs/pumita-windows.md) |
| Compare the Qwen4 packs and check requirements | [Models and compatibility](docs/pumita-models.md) |
| Call the OpenAI-compatible API and stream a follow-up | [Two-turn example](docs/pumita-api.md) |
| Quantize your own routed experts | [Eight-expert tutorial](docs/pumita-quickstart.md) · [Qwen4 BF16](docs/pumita-qwen4.md) |
| Add a model or contribute | [Adapter examples](docs/pumita-adapter-examples.md) · [Contribution guide](CONTRIBUTING.md) |

## What Pumita does

Pumita calibrates and encodes routed MoE projections. The Python library
plans uniform H64, mixed H64/Q4 or explicit per-projection allocations.
HIP encodes each expert. The [Caldera fork](https://github.com/casanovaalonso/caldera)
serves supported Qwen4 exports. [Mistral 5 Nano](docs/pumita-mistral5-nano.md)
uses two projections and a separate experimental runtime. It is not a kit model.

Planning works on CPU with synthetic arrays. See the [adapter contract](docs/pumita-architecture.md)
and [provenance requirements](docs/pumita-provenance.md) for other inputs.

## Choose one model

Start with `qwen4:2.25` for more memory headroom or `qwen4:2.75` for a mixed
allocation that tracked BF16 more closely in earlier measurements.
See [sizes, aliases and engine compatibility](docs/pumita-models.md).

## What we measured

Windows x64, RX 9070 XT (16 GiB), 32 GiB host RAM, ROCm/HIP 7.2.1.
The comparison below uses the same development inputs for all three models.
Lower perplexity and lower divergence from BF16 are better.

| Pack | Perplexity | KL from BF16 (nats) | MMLU subset |
| --- | ---: | ---: | ---: |
| H64 uniform | 4.99997 | 0.16817 | 369/456 |
| D275 mixed | 4.97541 | 0.10889 | 372/456 |
| Caldera STQ | 4.94361 | 0.07902 | 373/456 |

D275 narrowed the gap to STQ on 8,128 scored positions. One answer on a
reused subset cannot establish equal quality. On four short prompts D275
generated **93.39 tokens/s** with direct PLE reads, or **76.00 tokens/s**
including prompt time. This was an earlier development build, with no
speculative decoding. The timing study had memory pressure and an incomplete
STQ run. See the [protocol](experiments/trellis_hip/QWEN_D275.md#development-measurements)
and [raw metrics](results/qwen4-caldera/d275.json) before comparing speeds.

The validated
starting point is 1,024 tokens of context and one active user. Other GPUs,
longer contexts and concurrent requests need their own checks.

## Developer references

- [Build the native tools](docs/pumita-build.md) and [check the wheel and ZIP](docs/pumita-validation.md).
- [Manual Caldera setup](docs/qwen4-amd-windows.md) is for developers building the reader separately.
- [Earlier experiments](docs/legacy-experiments.md) records how to recover previous backends.
- [Third-party notices](THIRD_PARTY_NOTICES.md) and [Qwen pack license](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/blob/main/LICENSE).
