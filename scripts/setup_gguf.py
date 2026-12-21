"""Build the pinned reader and server from a Windows x64 developer prompt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_sources import patch_bytes, verify_sources

ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT / "build/reader"
BUILD = ROOT / "build/amd-fork-serve"


def prepare_reader(repository=None):
    lock = json.loads((ROOT / "deps/sources.lock.json").read_text())
    reader = lock["reader"]
    FORK.parent.mkdir(exist_ok=True)
    if not FORK.exists():
        with tempfile.TemporaryDirectory(dir=FORK.parent) as temp:
            dest = Path(temp) / "checkout"
            dest.mkdir()

            def git(*args, data=None):
                subprocess.run(["git", "-C", dest, *args], input=data, check=True)

            git("init", "-q")
            git("config", "core.autocrlf", "false")
            source = Path(repository).resolve() if repository else reader["repository"]
            git("fetch", "--depth=1", source, reader["commit"])
            git("checkout", "--detach", reader["commit"])
            git("apply", "--index", "-", data=patch_bytes(lock, ROOT))
            dest.rename(FORK)
    verify_sources(lock, {"project": ROOT, "llama": FORK}, snapshot=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", help="Local Git mirror containing the pinned revision")
    args = parser.parse_args()
    prepare_reader(args.repository)
    subprocess.run([sys.executable, "-m", "pip", "install", "numpy>=2.2.6", "tqdm",
                    "pyyaml", "requests"], check=True)
    subprocess.run(["cmake", "-S", FORK, "-B", BUILD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                    "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=OFF", "-DGGML_VULKAN=ON", "-DGGML_VULKAN_USE_SDK_SHADERC=ON",
                    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=ON",
                    "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_OPENSSL=OFF",
                    "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_TOOLS=ON"], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "llama-server", "llama-quantize",
                    "--parallel", "4"], check=True)


if __name__ == "__main__":
    main()
