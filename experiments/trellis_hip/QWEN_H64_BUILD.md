# Build the Qwen4 H64 encoder on Windows x64

Open an x64 Visual Studio developer shell with MSVC, dumpbin, the Windows SDK,
CMake 3.24 or newer and Ninja on PATH. Set HIP_PATH to the Windows HIP
SDK 7.2.1 root. The example uses an already initialized ROCm 7.2.1
development SDK staged outside the checkout. See [SDK setup](QWEN_H64_WINDOWS.md#build-caldera). Adjust the path to your SDK.
The tested layout has `lib/llvm/bin/clang++.exe`, `lib/llvm/amdgcn/bitcode`,
`include/hip/hip_version.h`, `lib/amdhip64.lib` and `bin/amdhip64_7.dll`.
The build used VS 2026 Build Tools, MSVC 14.50 and CMake 4.1.
From the Quantizame Esta repository root in Developer PowerShell, run

```powershell
$env:HIP_PATH = (Resolve-Path ../build/py721/_rocm_sdk_devel).Path
cmake -P experiments/trellis_hip/build_qwen_h64.cmake
```

The default output is
`build/trellis-hip/qwen-quality/hip721/refined/trellis_tiled.dll`, the path used
by `qwen_bf16_encode.py`. For an external build directory use

```powershell
cmake -DOUT=../build/encoder-hip721 -P experiments/trellis_hip/build_qwen_h64.cmake
```

Pass that directory to the encoder via `--encoder`. Use a dedicated
directory. The script resets cached HIP and Trellis options on each
configuration. Use a fresh directory after changing compilers or SDKs.

The script checks for HIP 7.2.1 headers (patch 53211), requires the HIP 7 runtime in
the SDK and checks the linked DLL imports with dumpbin. It disables
`HIP64_MSVC_GUARDS`. The previous HIP 6.4 recipe is preserved in commit
`a8cc751`. Keep HIP_PATH set to the same 7.2.1 root when running the encoder.

The script builds only the existing `trellis_tiled` target with Ninja.
It selects gfx1201, circular Viterbi, reranking, refinement, three scale
seeds, beam width four and the FP64 row solver. The expected runtime
values are `trellis_mode() == 2` and `trellis_ablation() == 3`. Building
requires neither model data nor a second source checkout. Record the
printed SHA-256 for each run. Independent builds can produce different
DLL hashes even with the same compiler options.

## Check the build without running GPU code

```powershell
cmake -P tests/check_qwen_h64_build.cmake
```

This optional test uses dumpbin from the developer shell. It creates a
unique directory under `build/`, tests rejection of HIP 6.4 headers,
seeds conflicting options and checks the compiler flags, HIP 7 dependency
and key exports. It leaves the build for inspection. Checking the actual
mode values and encoded bytes requires a separate HIP execution.
