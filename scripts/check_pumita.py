"""Build and test the installed wheel outside the checkout, without using a GPU.

Run with CPython 3.12 after installing NumPy from h64-cpu-win.lock and the
setuptools/wheel build tools. This script makes no network requests. All test
files and generated example data live in an automatically removed temp folder.
"""

import argparse
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command, *, cwd, env):
    display = list(map(str, command))
    if "-c" in display:
        display[display.index("-c") + 1] = "[installed-package dependency controls]"
    print("Running", " ".join(display), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Test an already built wheel")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("CPython 3.12 is required by the pinned CPU dependency lock")
    numpy = importlib.util.find_spec("numpy")
    if numpy is None:
        parser.error("Install requirements/h64-cpu-win.lock first")
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", *[k for k in env if k.startswith("PUMITA_TEST_")]):
        env.pop(key, None)
    env.update(
        PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    with tempfile.TemporaryDirectory(prefix="pumita-wheel-check-") as temporary:
        work = Path(temporary)
        if work.is_relative_to(ROOT):
            raise RuntimeError("The wheel check must run outside the checkout")
        wheel = args.wheel.resolve() if args.wheel else None
        if wheel is None:
            wheels = work / "wheels"
            run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "pip",
                    "wheel",
                    ROOT,
                    "--no-deps",
                    "--no-build-isolation",
                    "--no-index",
                    "--wheel-dir",
                    wheels,
                ],
                cwd=work,
                env=env,
            )
            built = list(wheels.glob("*.whl"))
            if len(built) != 1:
                raise RuntimeError("Expected exactly one newly built wheel")
            wheel = built[0]
        venv_dir = work / "venv"
        venv.EnvBuilder(with_pip=True).create(venv_dir)
        python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site = (
            (venv_dir / "Lib/site-packages")
            if os.name == "nt"
            else (venv_dir / "lib/python3.12/site-packages")
        )
        # Reuse the caller's already installed, lock-verified NumPy. No pip
        # resolution, model downloads, GPU runtime or source package is added.
        # Do not expose unrelated packages from the developer environment.
        source = Path(numpy.origin).parent
        # pip check must see the same NumPy distribution as the interpreter.
        metadata = source.with_name(f"numpy-{importlib.metadata.version('numpy')}.dist-info")
        shutil.copytree(metadata, site / metadata.name)
        shutil.copytree(source, site / "numpy", ignore=shutil.ignore_patterns("__pycache__"))
        libraries = source.with_name("numpy.libs")
        if libraries.exists():
            shutil.copytree(libraries, site / "numpy.libs")
        run([python, "-I", "-m", "pip", "install", "--no-index", "--no-deps", wheel], cwd=work, env=env)
        run([python, "-I", "-m", "pip", "check"], cwd=work, env=env)
        verification = r"""
from pathlib import Path
import ctypes
from hashlib import sha256
import importlib
import json
import sys
import numpy
import pumita
package = Path(pumita.__file__).resolve()
assert package.is_relative_to(Path(sys.prefix).resolve()), package
assert not package.is_relative_to(Path(sys.argv[1]).resolve()), package
class NoExternalPlugin:
    def find_spec(self, name, *args):
        if name.startswith(('qwen', 'hip_encoder', 'torch', 'transformers', 'caldera', 'gguf')):
            raise AssertionError('Undeclared plugin dependency: ' + name)
sys.meta_path.insert(0, NoExternalPlugin())
def no_device_library(*args, **kwargs):
    raise AssertionError('Import attempted to load a device library')
ctypes.CDLL = no_device_library
for name in ('pumita.adapters.arrays', 'pumita.adapters.qwen4', 'pumita.adapters.mistral5_nano',
             'pumita.quantizers', 'pumita.policies', 'pumita.exporters.caldera'):
    importlib.import_module(name)
from pumita.cli import level_table
table = level_table().resolve()
assert table.is_relative_to(package.parent), table
assert sha256(table.read_bytes()).hexdigest() == 'ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f'
for name in ('qwen_h64_smoke.json', 'qwen_h64_smoke_d275.json'):
    receipt = package.parent / 'runtime' / name
    cases = json.loads(receipt.read_bytes())
    assert isinstance(cases, list) and len(cases) == 5, receipt
print('Installed package:', package)
"""
        run([python, "-I", "-c", verification, ROOT], cwd=work, env=env)
        tests = work / "tests"
        tests.mkdir()
        selected = sorted((ROOT / "tests").glob("test_pumita*.py"))
        if not selected:
            raise RuntimeError("No Pumita tests found")
        for path in selected:
            shutil.copy2(path, tests / path.name)
        # Independent historical decoder is a test oracle only. Copy its CPU
        # helpers, never the source pumita package, into this isolated fixture.
        legacy = work / "experiments/trellis_hip"
        legacy.mkdir(parents=True)
        for name in (
            "qwen_bf16_expert_error.py",
            "qwen_bf16_encode.py",
            "qwen_bf16_shards.py",
            "qwen_h64_contract.py",
            "qwen_h64.py",
            "qwen_moment_parity.py",
            "hip_encoder.py",
            "qwen_hip_sdk.py",
        ):
            shutil.copy2(ROOT / "experiments/trellis_hip" / name, legacy / name)
        run(
            [python, "-I", "-B", "-m", "unittest", "discover", "-s", tests, "-p", "test_pumita*.py", "-v"],
            cwd=work,
            env=env,
        )
        cli = venv_dir / ("Scripts/pumita.exe" if os.name == "nt" else "bin/pumita")
        destination = work / "example"
        captures = work / "example-captures"
        stats = work / "stats.json"
        for command in (
            ["--help"],
            ["example", destination, "--dataset", captures],
            ["inspect", destination],
            ["calibrate", destination, "--dataset", captures, "--output", stats],
            ["plan", stats, "--bpw", "2.75", "--policy", "mixed-expert"],
        ):
            run([cli, *command], cwd=work, env=env)
    print("Installed wheel CPU tests and CLI checks passed.", flush=True)


if __name__ == "__main__":
    main()
