# Choose a model

Use the [Windows kit](pumita-windows.md) for either official Qwen4 pack.
Both include the tokenizer and dense weights. The bit rates describe the routed
experts. The download includes the rest of the model too.

- Start with **2.25** for the smaller file and more VRAM headroom.
- Choose **2.75** if you have room for the larger pack. In an earlier
  development comparison over 8,128 positions its KL divergence from BF16
  was 0.10889 nats versus 0.16817 for 2.25. These results concern those
  inputs and builds. They do not predict the quality of every task.

## Compatibility

<!-- catalog:start -->
Catalog v1 · windows-x64 · RX 9070 XT (gfx1201) · HIP 7.2.1 · Caldera H64 reader (qwen4exp)

| Model | Alias | Expert codecs | Complete file | Pinned revision |
| --- | --- | --- | ---: | --- |
| `qwen4:2.25` | `2.25` | H64 | 23.58 GiB | [44417fb084](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/tree/44417fb084ab5f0c48e40c7c23231a4e2ea079b8) |
| `qwen4:2.75` | `2.75` | H64 + Q4 | 25.46 GiB | [9e70848995](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/tree/9e708489955a6a05e8de3a15028e3c99ff9ecf8a) |

SHA-256 of each complete file

- qwen4:2.25 · `26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3`
- qwen4:2.75 · `e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23`
<!-- catalog:end -->

The reference machine runs Windows 11 x64 with 16 GiB VRAM, 32 GiB host RAM,
CPython 3.12 x64 and PowerShell 7.3+. Use the development SDK and a working
Radeon driver. The current starting profile is one active user and 1,024
positions. Validation of 4K and 8K conversations is pending. These are alpha
builds. A generic STQ reader or a GGUF application cannot load the H64 files.

Reserve more than 49.04 GiB for both downloads, with additional free space
for setup, logs, temporary files and Windows paging. The same kit can register
both or use a file on another disk. Use `models` to inspect registration and
`verify --mode integrity` to check actual bytes. See the [API guide](pumita-api.md)
for chat completions.

## Other inputs

A locally exported Qwen4 2.75 file requires its own trusted digest.
It supports integrity and load checks. Only the two official packs have
pinned greedy responses for regression and benchmarking.

Mistral 5 Nano is an experimental, separate hybrid runtime. Its MXFP4 input,
two routed projections and teacher captures follow a different conversion path.
The Qwen kit cannot install it. Dense Muse experiments are maintained separately.
