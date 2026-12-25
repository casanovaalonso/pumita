# Build the Qwen4 H64 encoder on Windows x64

Open an x64 Visual Studio developer shell with MSVC, the Windows SDK,
CMake 3.24 or newer and Ninja on PATH. Set HIP_PATH to the Windows HIP
SDK 6.4 root. Tested with VS 2026 Build Tools, MSVC 14.50 and CMake 4.1.
From the Quantizame Esta repository root in Developer PowerShell, run

```powershell
$env:HIP_PATH = 'C:\Program Files\AMD\ROCm\6.4'
cmake -P experiments/trellis_hip/build_qwen_h64.cmake
```

The default output is
`build/trellis-hip/qwen-quality/refined/trellis_tiled.dll`, the path used
by `qwen_bf16_encode.py`. For an external build directory use

```powershell
cmake -DOUT=../build/encoder -P experiments/trellis_hip/build_qwen_h64.cmake
```

Pass that directory to the encoder via `--encoder`. Use a dedicated
directory. The script resets cached HIP and Trellis options on each
configuration. Use a fresh directory after changing compilers or SDKs.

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
unique directory under `build/`, seeds conflicting experiment settings,
rebuilds the encoder and checks the compiler flags, HIP 6 dependency
and key exports. It leaves the build for inspection. Checking the actual
mode values and encoded bytes requires a separate HIP execution.
