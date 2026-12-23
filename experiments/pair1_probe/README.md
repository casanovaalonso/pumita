# PAIR1 decoding on Radeon RX 9070 XT

This independent HIP microbenchmark tests one design choice in
[Caldera's Basalt kernel](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/src/kernels/cuda/exl3_kernels.cu#L31-L54).
PAIR1 derives two half precision weights from a 16-bit window via integer
multiplication, rotation, masking and packed half arithmetic. The generator
reads [Caldera's Sushi-derived parameters](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/stq.py)
as data. The reference rotates by 3 or 19 bits. The HIP variant folds the
extra 16 bits into the second mask. No external kernels or tables are bundled.

## Measurement

Windows x64, HIP SDK 6.4, gfx1201. [Recorded rounds](timing.csv) use
4,194,304 random words, five overlapping windows per word and one weighted
FP32 sum per thread. Each launch consumes 41,943,040 synthetic weights.
After 90 warmup launches, rotate the three cases over 21 rounds and time
40 launches per case with HIP events. Times are microseconds per launch.

| Operation | Median | Interquartile range |
| --- | ---: | ---: |
| PAIR1 arithmetic, 2 bits per weight | 38.3375 | 38.1135–38.5890 |
| Identical PAIR1 pairs in a 256 KiB lookup table | 288.2715 | 287.6525–289.1500 |
| Two 12-bit indices into our 16 KiB FP32 table | 67.9680 | 67.4680–68.5100 |

The first two implementations produce identical output bits on the timed
input. Arithmetic was 7.52 times as fast as the synthetic PAIR1 table.
The third measures lookup cost with a different codebook. It uses raw
indices and omits the production bit layout. Its 1.77 ratio to arithmetic
cannot predict model speed. Neither Vulkan nor the full Caldera kernel
was timed. This excludes real scales, input transforms, expert routing,
matrix reductions, model quality and encoding time.

All 1,376,256 state/rate pairs matched NumPy bit for bit. Flipping one bit
at offset 16396 of a temporary reference triggered a mismatch at n=24.
Separately, our previous scalar reader (experiments/trellis-caldera/pair_check.py)
at commit 8d4910b matched all 21 official checksums on 63 tiles.
These tests cover decoding. They do not establish parity with the encoder
that produced a particular community checkpoint.

## Reproduce

Use the repository root, Python with NumPy, a sibling patched llama.cpp
and a local Caldera checkout at 52bef0b1751db3b2adfcc7ad9a484d63db241ffb.
Use x64 Developer PowerShell with AMD HIP SDK bin on PATH and HIP_PATH set.
Select the discrete GPU index from hipInfo.exe before running. Only expose
that GPU because this executable targets gfx1201. On this host the integrated
GPU was device 0 and the discrete card was device 1.

~~~powershell
New-Item -ItemType Directory -Force build/kernel-study | Out-Null
python experiments/pair1_probe/reference.py ../caldera/tools/convert/stq.py ../llama.cpp/ggml/src/trellis2-table.inc build/kernel-study/ref.bin
$env:HIP_VISIBLE_DEVICES = '1'
clang++ -x hip --offload-arch=gfx1201 -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ -D__CLANG_HIP_CMATH_H__ -D__CLANG_CUDA_COMPLEX_BUILTINS -O3 -std=c++20 experiments/pair1_probe/probe.hip -o build/kernel-study/probe.exe "-L$env:HIP_PATH/lib" -lamdhip64
& build/kernel-study/probe.exe build/kernel-study/ref.bin 0
~~~

The three header guards work around conflicting math declarations in
MSVC 14.51 and HIP 6.4 for this standalone probe only. It uses no complex
or transcendental math. Avoid applying these flags to the library.

## Integration decision

Keep existing Trellis checkpoints unchanged. Replacing their lookup with
PAIR1 changes the reconstructed weights. A candidate needs a distinct
format, an encoder and an equal-byte quality test before deployment.
The next performance comparison should time complete routed matrix-vector
products including layout and transforms on the same backend.

At AMD Quark revision 4e03ca4141aafe5f4d9bd742cc5d03f324773d57,
the [GGUF GPU encoder](https://github.com/amd/Quark/blob/4e03ca4141aafe5f4d9bd742cc5d03f324773d57/quark/torch/kernel/hw_emulation/csrc/gguf/gguf_encode.cu)
targets Q4_K, Q5_K, Q5_1, IQ4_NL and Q8_0. The inspected
[AITER interface](https://github.com/amd/Quark/blob/4e03ca4141aafe5f4d9bd742cc5d03f324773d57/quark/torch/kernel/aiter/gemm.py)
exposes FP8 operations. Neither replaces the Trellis decoder or the Q4_0
promotion path in Ember. No Quark speed claim follows from this inspection.

## Isolated SmolLM2 matrix validation

[Recorded results](smol-validation.json) use the BF16 layer 0 gate, up and
down tensors from SmolLM2-135M-Instruct, revision
12fd25f77366fa6b3b4b768ec3050bf629380bac. Source hashes refer to the raw
tensor bytes before slicing. Only those tensors are read. Each operation
is independent. No transformer forward pass or model benchmark is involved.

The HIP GEMV reads 2-bit PAIR1 tiles in pack order and implements
diagonal input scaling, normalized H128, the packed product, normalized
H128 and diagonal output scaling. It decodes weights directly from the
circular bit stream. The CPU check independently unpacks the bits and
materializes the equivalent dense matrix in FP64. The two-pass greedy
encoder creates fixtures only. These checks measure numerical agreement
for the same encoded weights, not fidelity to the original BF16 model.

The first case uses 512 input channels from up without padding. Full
matrices pad 576 to 640 before encoding. Input padding is zero. All output
channels are checked, including the padded tail of down, which a caller
would discard. Each case uses zero, first and last real basis vectors,
alternating signs and four seeded Gaussian vectors. Require exact zero for
zero input, absolute and relative tolerances of 1e-5 elementwise and
relative L2 below 2e-6 for each nonzero vector. All 32 passed on gfx1201.
A temporary build replacing the cyclic predecessor of word zero with
zero failed 10,752 of 12,288 elements in the first case.

To repeat, first generate ref.bin and select the discrete GPU as above.
Use the local snapshot path in validate.py. Run from x64 Developer
PowerShell with the same HIP toolchain.

~~~powershell
clang++ -x hip --offload-arch=gfx1201 -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ -D__CLANG_HIP_CMATH_H__ -D__CLANG_CUDA_COMPLEX_BUILTINS -O3 -std=c++20 experiments/pair1_probe/gemv.hip -o build/kernel-study/gemv.exe "-L$env:HIP_PATH/lib" -lamdhip64
$env:OPENBLAS_NUM_THREADS = '1'
python experiments/pair1_probe/validate.py build/kernel-study
~~~
