# Native HIP encoders

This directory owns the existing circular H64 LDLQ and signed Q4 implementations.
The production CMake project builds only `trellis_tiled.dll` and
`qwen_mixed_probe.dll`. It requires the Windows HIP 7.2.1 development SDK and an
x64 Visual Studio developer shell. `scripts/build_pumita.ps1` runs the recipes
and verifies the resulting runtime imports without executing a GPU test.

The H64 target fixes the existing tiled, beam-width 4, three-scale, circular
Viterbi, row-solve, rerank and refinement definitions. Both libraries retain
`-O3 -std=c++20 -shared -ffp-contract=off` and the `gfx1201` recipe target.
Names and exported entry points remain unchanged.

The headers retained for historical diagnostic configurations share the same
implementation. Their original paths under `experiments/trellis_hip` contain
include forwards, not separate kernel bodies. Historical build recipes forward
here; the historical CMake project retains its optional diagnostic targets.

CPU-only configuration validation:

```powershell
./scripts/build_pumita.ps1 -Sdk <HIP-SDK> -Python <python.exe> -CMake <cmake.exe> -CheckOnly
```

Build the two encoders with the same command without `-CheckOnly`. Add
`-Caldera <checkout>` to build the companion reader through
`build_qwen_caldera.py`, which imports SDK validation from the Pumita package.
The native project has no dependency on `experiments/`, `tools/` or `results/`.
