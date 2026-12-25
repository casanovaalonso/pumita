# Building Pumita native components on Windows

The Python wheel contains the reusable encoder bindings and CPU decoder. HIP
encoding additionally needs the two native DLLs built below. Native compilation
is opt-in; installation of the wheel does not compile code or open a GPU.

Use CPython **3.12 x64**, PowerShell **7.3+**, CMake **3.24+**, Ninja, Visual Studio
C++ build tools and the **HIP 7.2.1 development SDK**. The recipes check HIP header
version `7.2.53211` and the HIP 7 runtime. This build targets **gfx1201**. Open an
**x64 Visual Studio developer shell**, then start PowerShell there if necessary.
Keep the SDK path explicit when another HIP version is installed.

From the Pumita checkout, first validate the inputs without compilation, native
configuration, runtime loading, or GPU work. This check also works outside a
developer shell; it does not prove that the compiler can link a binary.

```powershell
.\scripts\build_pumita.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1' `
    -Python '.\.venv\Scripts\python.exe' -CheckOnly
```

Build the circular H64 LDLQ encoder and raw Q4 packer:

```powershell
.\scripts\build_pumita.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1' `
    -Python '.\.venv\Scripts\python.exe'
```

The default output is `<checkout>\build`. Pass `-Out 'D:\Pumita builds\trial'`
to choose another output root. Paths containing spaces are supported. `-CMake`
can select a CMake executable outside PATH. Reuse an output only with the same
sources and SDK; select a new output root after changing toolchains.

The result is `build\encoders\trellis_tiled.dll`,
`build\encoders\qwen_mixed_probe.dll` and the pinned
`build\encoders\levels.f32le`. `build\pumita-native.json` records their SHA-256
hashes. The H64 recipe enables circular Viterbi, reranking and refinement. The Q4
DLL retains its existing filename and export for compatibility; its payload is
raw 34-byte blocks, without a model-specific header.

Optionally build and package a dedicated **Caldera H64 fork checkout**:

```powershell
.\scripts\build_pumita.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1' `
    -Python '.\.venv\Scripts\python.exe' -Caldera 'D:\Sources\Caldera H64' `
    -Out 'D:\Pumita builds\trial' -Jobs 3 -Tag v0.7.3
```

This uses `build_qwen_caldera.py` with the tracked H64 table, builds
`basalt-device`, then calls Caldera's `tools\package_release.py --profile h64`.
Use the fork revision associated with the Pumita release; the script does not
clone or update it. The Caldera recipe builds its native test targets and runs
its selected CPU tests. It does not execute GPU tests. Caldera places executables
in its own `bin` directory, so use a dedicated checkout. The Ninja build tree is
`<Out>\caldera-build`; the runtime ZIP is under `<Out>\dist`, named
`basalt-<Tag>-windows-x64-h64.zip`. The package includes the server sources and
web assets selected by the H64 profile. The HIP SDK and its runtime libraries
remain an external dependency.

After building, explicitly opt in to a small hardware smoke test:

```powershell
$env:HIP_PATH = 'C:\SDKs\ROCm 7.2.1'
$env:HIP_VISIBLE_DEVICES = '0'
$env:PUMITA_TEST_ENCODER_DIR = "$PWD\build\encoders"
$env:PUMITA_TEST_TABLE = "$PWD\build\encoders\levels.f32le"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_pumita_codec.py -v
```

Without `PUMITA_TEST_ENCODER_DIR`, that test file runs CPU checks and skips the
HIP smoke. CPU H64 decoding reproduces the existing circular reader and signed,
interleaved inverse H64 transform. Matrices need columns divisible by 64; HIP H64
supports up to 16,384 columns and 65,535 rows, subject to its 32-bit workspace
index limit. Calibration Grams are **unnormalized** sums `X.T @ X`; pass their
row count separately. A zero count selects an identity moment.
