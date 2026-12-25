"""HIP 7.2 input checks shared by the Windows H64 encoder and launcher."""
import ctypes
from pathlib import Path
import re


def check_sdk(hip_bin: Path) -> Path:
    header = hip_bin.parent/"include/hip/hip_version.h"
    if not header.is_file():
        raise ValueError(f"Missing HIP 7.2 header: {header}")
    text = header.read_text(encoding="utf-8")
    for field, expected in (("MAJOR", "7"), ("MINOR", "2")):
        values = re.findall(rf"(?m)^[ \t]*#define[ \t]+HIP_VERSION_{field}[ \t]+(\d+)[ \t]*$", text)
        if values != [expected]:
            raise ValueError(f"Expected HIP SDK 7.2 in {header}")
    runtime = hip_bin/"amdhip64_7.dll"
    if not runtime.is_file() or not runtime.stat().st_size:
        raise ValueError(f"Missing or empty HIP 7.2 runtime: {runtime}")
    return runtime


def load_runtime(hip_bin: Path):
    """Select the SDK before loading the encoder. No calls during CPU preflight."""
    runtime = check_sdk(hip_bin)
    hip = ctypes.WinDLL(str(runtime.resolve()))
    version = ctypes.c_int()
    if hip.hipRuntimeGetVersion(ctypes.byref(version)) or version.value // 100000 != 702:
        raise ValueError(f"Expected HIP 7.2, got runtime code {version.value}")
    return hip, version.value


def check_encoder_imports(library: Path):
    """Catch an old encoder selected through --encoder before it can create a session."""
    encoder = ctypes.CDLL(str(library.resolve()))
    get_module = ctypes.windll.kernel32.GetModuleHandleW
    get_module.argtypes = [ctypes.c_wchar_p]
    get_module.restype = ctypes.c_void_p
    if get_module("amdhip64_6.dll"):
        raise ValueError(f"HIP 6 runtime loaded with {library}. Rebuild in a fresh HIP 7.2 directory.")
    return encoder
