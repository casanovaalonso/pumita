@echo off
setlocal
rem Run in an x64 Visual Studio developer shell. Pass the Caldera checkout for the HIP builds.
pushd "%~dp0" || exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /arch:AVX2 /fp:precise /LD blocks.cpp /Fe:blocks.dll
if errorlevel 1 exit /b 1
popd
if "%~1"=="" exit /b 0
if not exist "%~1\src\kernels\hip\trellis_h64\u2.cuh" exit /b 1
if not exist "%HIP_PATH%\lib\llvm\bin\clang++.exe" exit /b 1
set "CALDERA=%~f1"
pushd "%~dp0" || exit /b 1
for %%F in (vertical parity) do (
    "%HIP_PATH%\lib\llvm\bin\clang++.exe" -x hip --rocm-path="%HIP_PATH%" --hip-path="%HIP_PATH%" --rocm-device-lib-path="%HIP_PATH%/lib/llvm/amdgcn/bitcode" --offload-arch=gfx1201 -O3 -ffp-contract=off -std=c++17 -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -I"%HIP_PATH%/include" -I"%CALDERA%" -L"%HIP_PATH%/lib" -lamdhip64 -shared %%F.hip -o %%F.dll
    if errorlevel 1 exit /b 1
)
popd
exit /b 0
