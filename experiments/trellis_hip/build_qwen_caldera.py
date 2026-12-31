"""Build the Qwen4 H64 Caldera reader in an x64 Windows developer shell."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess

from qwen_hip_sdk import check_sdk

TABLE = Path(__file__).resolve().parents[2]/"formats/trellis-h64-v1/levels.f32le"
TESTS = ("expert_layout_test", "trellis_h64_cpu", "trellis_h64_parity", "trellis_h64_grouped",
         "qwen4exp_mapped_picks_test", "qwen4exp_pin_plan_test", "qwen4exp_window_rows_test",
         "gdn_hip_rounding")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stage_runtime(runtime, directory):
    """Do not replace an unrelated runtime already beside an executable."""
    dest = directory/runtime.name
    if not dest.exists():
        with runtime.open("rb") as source, dest.open("xb") as target:
            shutil.copyfileobj(source, target)
    if digest(dest) != digest(runtime):
        raise ValueError(f"Conflicting runtime in {directory}. Use a fresh checkout and output.")


def toolchain(sdk):
    root = sdk.as_posix()
    clang = sdk/"lib/llvm/bin"
    libraries = sdk/"lib/llvm/amdgcn/bitcode"
    runtime = check_sdk(sdk/"bin")
    for item in (clang/"clang.exe", clang/"clang++.exe", sdk/"lib/amdhip64.lib",
                 sdk/"bin/libhipblaslt.dll", sdk/"bin/amd_comgr0702.dll", sdk/"lib/cmake/hip/hip-config.cmake",
                 sdk/"lib/cmake/hipblaslt/hipblaslt-config.cmake", libraries):
        if not item.exists():
            raise ValueError(f"Incomplete 7.2.1 development SDK: missing {item}")
    flags = [f"--rocm-path={root}", f"--hip-path={root}",
             f"--rocm-device-lib-path={libraries.as_posix()}"]
    env = dict(os.environ, HIP_PATH=str(sdk), ROCM_PATH=str(sdk), HIP_PLATFORM="amd",
               HIPCXX=str(clang/"clang++.exe"), CMAKE_PREFIX_PATH=root,
               HIP_DEVICE_LIB_PATH=libraries.as_posix(), HIPFLAGS=subprocess.list2cmdline(flags))
    # CMake initializes cached flags and its toolchain from the inherited shell.
    # MSVC also reads CL/LINK variables independently of the CMake recipe.
    # Preserve the developer shell's INCLUDE/LIB/LIBPATH and tool discovery.
    for key in ("CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CL", "_CL_",
                "LINK", "_LINK_", "CMAKE_TOOLCHAIN_FILE"):
        env.pop(key, None)
    env["PATH"] = os.pathsep.join([str(sdk/"bin"), str(clang), env["PATH"]])
    return env, runtime


def check_prefill(cache, exact, option="BASALT_H64_PREFILL_EXACT"):
    expected = "ON" if exact else "OFF"
    entries = [v for v in cache.read_text(encoding="utf-8").splitlines()
               if v.startswith(option + ":")]
    # Earlier readers do not declare the option and leave it UNINITIALIZED.
    if not exact and entries in ([], [f"{option}:UNINITIALIZED=OFF"]):
        return
    if entries != [f"{option}:BOOL={expected}"]:
        raise ValueError(f"Expected {option}={expected}. Check the Caldera revision and build tree.")


def check_engine_owner(build, engine):
    # All Ninja trees under a checkout link to the same bin/basalt.exe.
    # Ninja can silently accept a newer binary from another configuration.
    if engine.is_file() and (build/".ninja_log").is_file():
        receipt = build/"h64-config.json"
        if not receipt.is_file() or json.loads(receipt.read_text(encoding="utf-8")).get("engine_sha256") != digest(engine):
            raise ValueError("Unverified bin/basalt.exe. Use a fresh --out and one build tree per Caldera checkout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--caldera", type=Path, required=True, help="Dedicated Caldera checkout")
    parser.add_argument("--out", type=Path, required=True, help="Dedicated Ninja build tree")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--configure-only", action="store_true")
    parser.add_argument("--cpu-avx2", action="store_true",
                        help="Build the experimental H64 CPU decoder for partial residency")
    parser.add_argument("--exact-prefill", action="store_true",
                        help="Enable compact, bit-preserving prefill for uniform Qwen4 H64 on gfx1201")
    parser.add_argument("--d275-prefill", action="store_true",
                        help="Enable compact, bit-preserving prefill for mixed Qwen4 D275 on gfx1201")
    args = parser.parse_args()
    sdk, source, build = (path.resolve() for path in (args.sdk, args.caldera, args.out))
    if args.jobs < 1 or not (source/"cmake/trellis_h64_mode.cmake").is_file() or source == build:
        parser.error("Expected Caldera H64 sources, a separate build tree and positive job count")
    env, runtime = toolchain(sdk)
    compiler = Path(env["HIPCXX"])
    cache = build/"CMakeCache.txt"
    if cache.exists():
        old = cache.read_text(encoding="utf-8").splitlines()
        for key, expected in (("CMAKE_HOME_DIRECTORY", source), ("CMAKE_HIP_COMPILER", compiler)):
            paths = [line.split("=", 1)[1] for line in old if line.startswith(key+":")]
            if len(paths) != 1 or Path(paths[0]) != expected:
                parser.error(f"{key} changed. Use a new build tree.")
    engine = source/"bin/basalt.exe"
    if not args.configure_only:
        check_engine_owner(build, engine)
    for directory in (source/"bin", build):
        if (directory/runtime.name).exists():
            stage_runtime(runtime, directory)

    def run(*argv):
        subprocess.run(argv, env=env, check=True)

    cpu_mode = "ON" if args.cpu_avx2 else "OFF"
    prefill_mode = "ON" if args.exact_prefill else "OFF"
    d275_mode = "ON" if args.d275_prefill else "OFF"
    run("cmake", "-G", "Ninja", "-S", source, "-B", build,
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_C_COMPILER={compiler.with_name('clang.exe')}",
        f"-DCMAKE_CXX_COMPILER={compiler}", f"-DCMAKE_HIP_COMPILER={compiler}",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={sdk.as_posix()}",
        "-DBASALT_HIP_ARCHES=gfx1201", "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
        "-DBASALT_BACKEND=HIP", "-DBASALT_MODELS=qwen4exp", f"-DBASALT_H64_TABLE={TABLE}",
        f"-DBASALT_H64_CPU_AVX2={cpu_mode}",
        "-UBASALT_H64_PREFILL_EXACT", f"-DBASALT_H64_PREFILL_EXACT={prefill_mode}",
        "-UBASALT_H64_PREFILL_D275", f"-DBASALT_H64_PREFILL_D275={d275_mode}",
        "-DBASALT_H64_DECODE=AUTO", "-DBUILD_TESTING=ON", "-DBASALT_BUILD_BENCH=OFF")
    check_prefill(cache, args.exact_prefill)
    check_prefill(cache, args.d275_prefill, "BASALT_H64_PREFILL_D275")
    if args.cpu_avx2 and "BASALT_H64_CPU_AVX2:BOOL=ON" not in cache.read_text(encoding="utf-8").splitlines():
        raise ValueError("This Caldera checkout does not support the AVX2 experiment")
    if args.configure_only:
        # A later standalone Ninja test build needs the same app-local runtime
        # as the full build. Windows may resolve a system DLL before PATH.
        stage_runtime(runtime, build)
        return
    run("cmake", "--build", build, "--target", *TESTS, "basalt", "-j", str(args.jobs))
    for binary in [engine, *(build/(name+".exe") for name in TESTS)]:
        imports = subprocess.check_output(["dumpbin", "/dependents", binary], env=env).lower()
        if b"amdhip64_6.dll" in imports or (binary == engine and b"amdhip64_7.dll" not in imports):
            raise ValueError(f"Unexpected HIP imports in {binary}")
    for directory in (engine.parent, build):
        stage_runtime(runtime, directory)
    run("ctest", "--test-dir", build, "-R",
        "^(expert_layout_test|trellis_h64_(cpu|mode)|qwen4exp_(mapped_picks|pin_plan|window_rows)_test)$",
        "--no-tests=error", "--output-on-failure")
    files = (engine, runtime, sdk/"bin/libhipblaslt.dll", sdk/"bin/amd_comgr0702.dll",
             compiler, TABLE, *(build/(name+".exe") for name in TESTS))
    report = {str(path): digest(path) for path in files}
    (build/"h64-build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sidecar = dict(cpu_avx2=args.cpu_avx2, exact_prefill=args.exact_prefill,
                   d275_prefill=args.d275_prefill, engine_sha256=report[str(engine)],
                   cmake_sha256=digest(source/"CMakeLists.txt"), cache_sha256=digest(cache),
                   recipe_sha256=digest(Path(__file__)))
    (build/"h64-config.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print("Basalt SHA-256", report[str(engine)])


if __name__ == "__main__":
    main()
