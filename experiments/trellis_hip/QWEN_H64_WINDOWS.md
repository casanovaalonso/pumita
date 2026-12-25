# Qwen4 H64 on the RX 9070 XT

This path targets Windows x64, one gfx1201 card, HIP SDK 6.4 and Caldera.
The legacy GGUF and Vulkan experiments are independent of these commands.
Run commands from the Quantizame Esta root. Use an x64 Visual Studio
developer PowerShell with CMake and Ninja. Check the exit status after each
command and keep the build directories separate.

## CPU checks

Use a fresh CPython 3.12 x64 environment. The minimal suite runs with
NumPy only. It tests the pinned export verifier using synthetic files,
the encoder boundary, worker setup and the server protocol. It does not
run a model. The private source test skips if the original traces are
absent. The PyTorch PLE tests run separately in the teacher environment.

```powershell
python -I -m pip install --only-binary=:all: --require-hashes -r requirements/h64-cpu-win.lock
python -EBs -m unittest tests.test_qwen_bf16_corpus tests.test_qwen_bf16_encode tests.test_qwen_bf16_metrics tests.test_qwen_bf16_pipeline tests.test_qwen_bf16_resume tests.test_qwen_bf16_shards
python -EBs -m unittest discover -s tests -p 'test_qwen_h64*.py'
```

## Build Caldera

Use the [corrected Caldera source](https://github.com/casanovaalonso/caldera/tree/89631f5c44d253d16bfc7ec3ed37cac9829b7625)
in a sibling directory. The extra HIP compiler definition enables the
synchronised warp built-ins on SDK 6.4. The table activates the circular
reader. Confirm `AUTO -> 4 for gfx1201` in the configure log.

```powershell
$env:HIP_PATH = 'C:\Program Files\AMD\ROCm\6.4'
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
$env:HIPCXX = "$env:HIP_PATH\bin\clang++.exe"
$table = (Resolve-Path formats/trellis-h64-v1/levels.f32le).Path
$c = (Resolve-Path ../caldera).Path
$b = Join-Path $PWD build/caldera-h64
cmake -G Ninja -S $c -B $b -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang.exe -DCMAKE_CXX_COMPILER=clang++.exe `
  -DCMAKE_HIP_COMPILER=clang++.exe -DCMAKE_HIP_FLAGS=-DHIP_ENABLE_WARP_SYNC_BUILTINS `
  -DBASALT_HIP_ARCHES=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 `
  -DBASALT_BACKEND=HIP -DBASALT_MODELS=qwen4exp "-DBASALT_H64_TABLE=$table" `
  -DBASALT_H64_DECODE=AUTO -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF
cmake --build $b --target trellis_h64_cpu trellis_h64_parity trellis_h64_grouped basalt -j 3
# In fresh output directories place the SDK runtime beside each executable.
# File.Copy refuses to overwrite an existing DLL. For a rebuild compare its hash.
foreach ($dir in @("$c/bin", $b)) {
  [IO.File]::Copy("$env:HIP_PATH/bin/amdhip64_6.dll", "$dir/amdhip64_6.dll")
}
ctest --test-dir $b -R '^trellis_h64_(cpu|mode)$' --no-tests=error --output-on-failure
python -IB "$c/tools/convert/test_trellis_h64.py"
python -IB "$c/tests/kernels/test_h64_windows.py"
python -IB "$c/tests/kernels/test_h64_wmma.py" $table
```

The default Basalt executable is `bin/basalt.exe` under the Caldera source tree.
Use [the launcher](QWEN_H64_SERVE.md) with the official pack for
inference. It needs neither the teacher nor the quantizer toolchain.
Record the executable and loaded runtime hashes for each build. Use
`--smoke` on both profiles before comparing performance.

## Generate the routed experts

For a local rebuild, use the [HIP encoder](QWEN_H64_BUILD.md) and
[BF16 pipeline](QWEN_BF16.md). Keep the original 33-shard snapshot,
its HF metadata and index, the teacher packages and
[exported corpus](QWEN_BF16_CORPUS.md) available offline. The expert
banks come directly from BF16. The published pack also needs a verified
STQ PAIR1 base for the sections outside the routed experts.

```powershell
$banks = 'D:\work\qwen4\banks'
$base = 'D:\models\Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt'
$pack = 'D:\models\reconstructed.basalt'
python -IB "$c/tools/convert/trellis_h64.py" --source $banks --check-layer 0
python -IB "$c/tools/convert/trellis_h64.py" --source $banks --base $base --out $pack
Get-FileHash -Algorithm SHA256 $pack
```

The official uniform pack has 25,322,475,195 bytes and SHA-256
`26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3`.
A different hash needs an investigation before using this regression.

## GPU validation

Choose the physical HIP index for your own machine. Confirm the GPU name
and PCI address in the logs. Reserve the card exclusively for measurements.
The following commands actually run GPU work. The real-layer test needs a single bank
fixture generated from the verified banks above. Passing a full model
to this particular test will fail the one-layer layout check.

```powershell
$env:HIP_VISIBLE_DEVICES = '1'
& "$b/trellis_h64_parity.exe" $table
& "$b/trellis_h64_grouped.exe"
$fixture = Join-Path $b layer0.basalt
python -EBs "$c/tools/convert/trellis_h64_fixture.py" --source $banks --layer 0 --out $fixture
& "$b/trellis_h64_grouped.exe" --real-layer $fixture
python -IB "$c/tools/convert/test_trellis_h64.py" --reader "$b/trellis_h64_grouped.exe"
```

The real-layer test compares intermediate and output activations and
checks the FP16 prefill weights. Its default inputs are unit vectors.
It does not replace a paired comparison against BF16 or a controlled
end-to-end benchmark.
