"""Verify the P01 project inputs and the staged llama.cpp overlay, without changing either tree."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess


# Required paths belong to the P01 profile, independently of the manifest
# under verification. New paths may be added to the lock without weakening it.
REQUIRED = {
    "project": frozenset("""
        CMakeLists.txt
        src/quant/calibrate_gguf.cpp
        quantize.py tools/quant_amd/gguf_encoder.py tools/quant_amd/gguf_calibration.py
        scripts/setup_gguf.py tests/serve_gguf.py
        tests/moe_logits.cpp evaluation/moe_scores.py evaluation/moe_audit.py evaluation/moe_reference.py evaluation/score.py
        cmake/Dependencies.cmake
        deps/reader-vulkan-luid.patch
        include/quant_amd/quant.h
        requirements/fit-win.lock
        results/trellis-amd/trellis2-decode.patch
        scripts/verify_sources.py
        shaders/activate.comp shaders/bench_gemv.comp shaders/bf16.glsl shaders/combine.comp
        shaders/debug_indices.comp shaders/delay.comp shaders/dense.comp
        shaders/engine_attention.comp shaders/engine_expert.comp shaders/engine_gdp.comp
        shaders/engine_h64.comp shaders/engine_index.comp shaders/engine_ldlq.comp
        shaders/engine_linear.comp shaders/engine_q2.comp shaders/engine_vec.comp
        shaders/expert_body.glsl shaders/fp32.comp shaders/gemv.comp shaders/p7_h64.comp
        shaders/p7_trellis.comp shaders/resident.comp shaders/rotate.comp shaders/router.comp
        shaders/rtr2.glsl shaders/smoke.comp shaders/trellis_encode.comp
        shaders/trellis_viterbi.comp shaders/ldlq_step.comp
        src/bench.cpp src/bench_vk.hpp src/block_layout.hpp src/cache.cpp src/cache.hpp
        src/expert.cpp src/expert.hpp src/expert_internal.hpp src/inference.cpp src/main.cpp
        src/moe.cpp src/moe.hpp src/record.hpp src/replay.inl src/trace.cpp src/vk_context.cpp
        src/vk_context.hpp src/vk_device.cpp src/vk_device.hpp
        src/quant/codec.cpp src/quant/codec.hpp src/quant/context.cpp src/quant/range.hpp
        src/quant/gguf.hpp tests/gguf_contract.cpp
        cmake/EncoderAssets.cmake profiles/qwen3-8b-base.json
        src/quant/cli.cpp src/quant/gguf_base.hpp src/quant/file_digest.hpp
        src/quant/ffn_stream.hpp src/quant/trellis_stream.hpp
        tests/gguf_base.cpp tests/gguf_digest.cpp tests/gguf_ffn.cpp tests/gguf_trellis.cpp
        tests/test_package_roundtrip.py tests/reference/compare_trellis.py tests/test_compare_trellis.py
        src/quant/device.hpp src/quant/doctor.cpp src/quant/dispatch.hpp
        src/quant/staging.hpp src/quant/q8_stream.hpp
        tests/gguf_staging.cpp tests/gguf_q8.cpp
        tests/amd_dispatch.cpp tests/quant_matmul.cpp tests/test_device_identity.py tests/reference/dispatch.py
        tests/check_qwen3_optimize.py tests/check_qwen3_viterbi.py tests/qwen3_choices.cpp
        tests/qwen3_backend.hpp tests/qwen3_logits.cpp tests/check_qwen3_logits.py
        tests/qwen3_generate.cpp tests/check_qwen3_generate.py
        tests/block.cpp tests/cache.cpp tests/codec.cpp tests/p7_vulkan.cpp
        tests/quant_codec.cpp tests/quant_ggml.cpp tests/reference/trellis.py
        tests/router.cpp tests/smoke.cpp tests/t4.cpp
        tests/test_source_lock.py tests/test_qwen3_paths.py
        tools/amd_q2.py tools/qwen3_calibrate.py tools/qwen3_joint.py tools/qwen3_ldlq.py
        tools/qwen3_optimize.py tools/qwen3_refit.py tools/qwen3_sum_inputs.py
        tools/qwen3_trellis.py tools/vk_engine.py
        tools/quant_amd/__init__.py tools/quant_amd/artifact.py tools/quant_amd/finetune.py
        tools/quant_amd/fisher.py tools/quant_amd/joint.py tools/quant_amd/model.py
        tools/quant_amd/sequential.py
        tools/quant_amd/device.py
    """.split()),
    "llama": frozenset("""
        CMakeLists.txt LICENSE ggml/include/ggml-cpp.h
        ggml/include/ggml-alloc.h ggml/include/ggml-backend.h ggml/include/ggml-cpu.h
        ggml/include/ggml-opt.h ggml/include/ggml.h ggml/include/gguf.h
        ggml/src/ggml-quants.c ggml/src/ggml-quants.h ggml/src/ggml.c ggml/src/trellis2-table.inc
        ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-cpu/ggml-cpu.cpp
        ggml/src/ggml-vulkan/ggml-vulkan-codegen.cpp ggml/src/ggml-vulkan/ggml-vulkan-types.h
        ggml/src/ggml-vulkan/ggml-vulkan.cpp
        ggml/src/ggml-vulkan/cmake/shaderc.cmake
        ggml/src/ggml-vulkan/vulkan-shaders/LICENSE.lookatmyquant
        ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl
        ggml/src/ggml-vulkan/vulkan-shaders/trellis2_h64.comp
        ggml/src/ggml-vulkan/vulkan-shaders/trellis2_id.comp
        ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp
        gguf-py/gguf/__init__.py gguf-py/gguf/constants.py
        include/llama-cpp.h include/llama.h
    """.split()),
}


def git(root, *args, data=None):
    cmd = ["git", "--no-optional-locks", "-C", root, *args]
    result = subprocess.run(cmd, input=data, capture_output=True)
    if result.returncode:
        raise ValueError(f"{root}: git {args[0]}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def paths(root, *args):
    return set(git(root, *args, "-z").decode().split("\0")) - {""}


def read(root, name):
    path = root / name
    if (not name or Path(name).anchor or
            not path.is_file() or path.resolve().relative_to(root).as_posix() != name):
        raise ValueError(f"Missing or invalid source: {name}")
    return path.read_bytes().replace(b"\r\n", b"\n")


def check(data, expected, label):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def check_includes(roots, files):
    # Inspect every project translation unit AND every listed header, including GLSL.
    # Reader internals are covered separately by the base commit and exact overlay.
    for tree, entries in files.items():
        for name in entries:
            if tree == "llama" and not name.startswith(("include/", "ggml/include/")):
                continue
            if Path(name).suffix not in {".h", ".hpp", ".c", ".cpp", ".inl", ".glsl", ".comp"}:
                continue
            source = read(roots[tree], name)
            dirs = [(tree, Path(name).parent), ("project", Path("src")),
                    ("project", Path("include")),
                    ("llama", Path("include")), ("llama", Path("ggml/include")),
                    ("llama", Path("ggml/src"))]
            for token in re.findall(rb'^\s*#\s*include\s*"([^"]+)"', source, re.M):
                for key, base in dirs:
                    target = (base / token.decode()).as_posix()
                    if (roots[key] / target).is_file():
                        if target not in files[key]:
                            raise ValueError(f"{name}: unlocked include {target}")
                        break
                else:
                    raise ValueError(f"{name}: missing include {token!r}")


def patch_bytes(lock, project):
    """Apply the historical decoder first, then the optional runtime API used by P03."""
    parts = []
    for key, path in (("patch", "results/trellis-amd/trellis2-decode.patch"),
                      ("identity_patch", "deps/reader-vulkan-luid.patch")):
        patch = lock["reader"].get(key)
        if not isinstance(patch, dict) or patch.get("path") != path:
            raise ValueError(f"Unexpected reader patch path: {key}")
        if any(not isinstance(patch.get(field), str) or not patch[field].strip()
               for field in ("origin", "license", "changes")):
            raise ValueError("Unidentified patch")
        data = read(Path(project).resolve(), path)
        check(data, patch["sha256"], path)
        parts.append(data)
    return b"".join(parts)


def verify_sources(lock, roots, *, snapshot=False):
    """Raise ValueError on drift. A snapshot only checks inventoried working files."""
    try:
        _verify(lock, {k: Path(roots[k]).resolve() for k in ("project", "llama")}, snapshot)
    except (KeyError, TypeError, AttributeError, OSError, OverflowError) as error:
        raise ValueError(f"Invalid source lock or checkout: {error}") from error


def _verify(lock, roots, snapshot):
    files, reader, table = lock["files"], lock["reader"], lock["table"]
    if lock["schema"] != 1 or set(files) != set(roots) or not re.fullmatch("[a-f0-9]{40}", reader["commit"]):
        raise ValueError("Invalid source lock schema or revision")
    for tree, required in REQUIRED.items():
        missing = required.difference(files[tree])
        if missing:
            raise ValueError(f"{tree}: missing required sources {sorted(missing)}")
    if table["path"] != "ggml/src/trellis2-table.inc":
        raise ValueError("Unexpected Trellis table path")
    if not isinstance(reader["repository"], str) or not reader["repository"].strip():
        raise ValueError("Unidentified reader")
    project, llama = roots["project"], roots["llama"]
    diff = patch_bytes(lock, project)
    for key, entries in files.items():
        for name, sha in entries.items():
            check(read(roots[key], name), sha, name)
    check_includes(roots, files)
    data = read(llama, table["path"])
    numbers = re.sub(rb"//[^\n]*", b"", data).strip().removesuffix(b",").split(b",")
    if len(numbers) != 4096 or table["path"] not in files["llama"]:
        raise ValueError("Expected 4096 locked Trellis values")
    binary = struct.pack("<4096f", *(float(n.strip().removesuffix(b"f")) for n in numbers))
    check(binary, table["sha256_fp32le"], table["path"])
    overlay = set(re.findall(r"^diff --git a/(\S+) b/\1$", diff.decode(), re.M))
    if not overlay or not overlay.issubset(files["llama"]):
        raise ValueError("Missing patched reader sources")
    if snapshot:
        return
    for key, root in roots.items():
        if Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
            raise ValueError(f"Not repository root: {root}")
        missing = set(files[key]) - paths(root, "ls-files")
        if missing:
            raise ValueError(f"{key}: untracked {sorted(missing)}")
        dirty = paths(root, "diff", "--name-only", "--no-renames")
        extra = paths(root, "ls-files", "--others")
        staged = paths(root, "diff", "--cached", "--name-only", "--no-renames")
        if dirty or extra or staged != (overlay if key == "llama" else set()):
            raise ValueError(f"{key}: unexpected changes {sorted(dirty | extra | staged)}")
    if git(llama, "rev-parse", "HEAD").decode().strip() != reader["commit"]:
        raise ValueError("Wrong llama.cpp revision")
    git(llama, "apply", "--cached", "--reverse", "--check", "-", data=diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--llama", type=Path)
    mode.add_argument("--export-patch", type=Path, help="write the verified patch to a new file")
    parser.add_argument("--snapshot", action="store_true", help="skip Git and patch application checks")
    args = parser.parse_args()
    try:
        lockfile = args.project / "deps/sources.lock.json"
        lock = json.loads(lockfile.read_text(encoding="utf-8"))
        if args.export_patch:
            payload = patch_bytes(lock, args.project)
            with args.export_patch.open("xb") as stream:
                stream.write(payload)
            parser.exit()
        verify_sources(lock,
                       {"project": args.project, "llama": args.llama}, snapshot=args.snapshot)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print("SNAPSHOT ONLY (Git unverified)" if args.snapshot else "Git sources verified")
