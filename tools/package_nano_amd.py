"""Package the Windows runtime without weights. Check the extracted launcher."""
from pathlib import Path
import tempfile
import zipfile
import subprocess
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
BIN = OUT / "amd-fork/bin"
MODEL = OUT / "Nano-Trellis2-MXFP4.gguf"
FORK = ROOT.parent / "llama.cpp"


def package():
    archive = OUT / "Nano-AMD-win64.zip"
    launcher = (ROOT / "tools/run_nano_amd.ps1").read_text(encoding="utf-8")
    launcher = launcher.replace("$PSScriptRoot/../build/amd-fork/bin/", "$PSScriptRoot/bin/")
    launcher = launcher.replace("$PSScriptRoot/../build/", "$PSScriptRoot/")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("llama-completion.exe","llama-completion-impl.dll","llama-common.dll",
                     "llama.dll","ggml.dll","ggml-cpu.dll","ggml-base.dll","ggml-vulkan.dll"):
            z.write(BIN/name, "bin/"+name)
        z.writestr("run_nano_amd.ps1", launcher)
        z.write(FORK/"LICENSE", "LICENSE.llama.cpp")
        z.write(FORK/"ggml/src/ggml-vulkan/vulkan-shaders/LICENSE.lookatmyquant","LICENSE.lookatmyquant")
        z.write(OUT/"amd-fork/license.cpp","third-party-licenses.txt")
        z.write(Path(os.environ["VULKAN_SDK"])/"Licenses/LICENSE.txt","NOTICE.vulkan-sdk.txt")
        z.writestr("README.txt", """Hybrid Nano for Windows x64, RX 9070 XT, Vulkan and the Visual C++ x64 runtime.
Extract the ZIP. Put Nano-Trellis2-MXFP4.gguf beside the launcher or provide its path with -Model.
The model is separate. The ZIP runs without Python.

Run in PowerShell from the extracted directory.
.\\run_nano_amd.ps1 -Prompt "The first three prime numbers are" -Tokens 20
.\\run_nano_amd.ps1 -Model "D:\\Models\\Nano-Trellis2-MXFP4.gguf" -CacheMiB 4096

Vulkan0 is the default. Check device order with .\\bin\\llama-completion.exe --list-devices
and use -Device Vulkan1 if appropriate. The default cache is 4096 MiB.
Use -CacheMiB 2048 when VRAM is limited.
This uses text completion without a chat template and the local fork's experimental Trellis2 format.
""")
    return archive


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT, prefix="Nano AMD ") as tmp:
        with zipfile.ZipFile(package()) as z:
            z.extractall(tmp)
        result = subprocess.run(["pwsh.exe","-NoProfile","-NonInteractive","-File",
            str(Path(tmp)/"run_nano_amd.ps1"),"-Model",str(MODEL),"-Tokens","12"],
            cwd=tmp, capture_output=True, timeout=240, check=False)
        (OUT/"nano-portable.log").write_bytes(result.stdout + result.stderr)
        result.check_returncode()
        if b"The capital of France is Paris" not in result.stdout + result.stderr:
            raise RuntimeError("Unexpected continuation, see build/nano-portable.log")
        print("PASS", result.stdout.decode(errors="replace")[:200])

