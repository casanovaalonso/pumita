# Explicit Qwen rocBLAS moments build on Windows

The production BF16 recipe still computes moments with NumPy. This opt-in
recipe compiles the existing `qwen_pipeline.hip` and `qwen_moments.hpp` as
`qwen_rocblas.dll`, independently of the production encoder build. It does not
change arithmetic or select this backend in any Python encoder. The DLL contains
the existing resident pipeline as well as its moment probe; this is not a new
standalone moments ABI.

Use a VS x64 developer prompt with CMake and Ninja. Provision the SDK from
`requirements/h64-rocm721-win.lock`, then run from the repository root:

```powershell
cmake -DHIP_ROOT=C:/path/to/py721/_rocm_sdk_devel -DOUT=C:/path/to/build/moments721 -DCHECK_ONLY=ON -P experiments/trellis_hip/build_qwen_moments.cmake
cmake -DHIP_ROOT=C:/path/to/py721/_rocm_sdk_devel -DOUT=C:/path/to/build/moments721 -P experiments/trellis_hip/build_qwen_moments.cmake
python -B -m unittest discover -s tests -p test_qwen_moments_build.py -v
```

The first command checks files and HIP 7.2.1 headers without creating a build,
compiling, or loading HIP/rocBLAS. The header alone cannot attest the wheel's
7.2.1 provenance. The second explicitly builds only `qwen_rocblas`, with gfx1201,
FP contraction disabled, reference kernel switches and compiler math wrappers
from the 7.2 SDK. `dumpbin` checks for ROCm 7 imports and rocBLAS, and rejects
ROCm 6 imports. Use a separate output directory: this recipe clears experimental
CMake switches in that directory. Nothing is installed or copied into production.

## Check the candidate on one complete layer

Use a completed BF16 work directory with inventory, all 40 teacher receipts,
the bank manifest, gpu.lock and a reference bank. Select the physical GPU first and use a new report path.

```powershell
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '6'
$env:HIP_VISIBLE_DEVICES = '0'
python -B experiments/trellis_hip/qwen_rocblas.py --root $model --work $work --dll $dll --layer 0 --rounds 1 --report $report
```

The control must regenerate the saved bytes. Serial and overlapped candidates
must agree with each other. A difference from the control produces a report
and a failing exit code. Candidates remain in memory. On gfx1201 with HIP
70253211 both variants agreed but changed 106,158 of 12,582,912 layer-zero
blocks relative to the control. Keep the NumPy reference for production.
