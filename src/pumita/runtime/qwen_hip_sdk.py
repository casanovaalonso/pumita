"""HIP 7.2.1 input checks shared by the Windows H64 encoder and launcher."""

import ctypes
import re
from pathlib import Path


def check_sdk(hip_bin: Path) -> Path:
    header = hip_bin.parent / "include/hip/hip_version.h"
    if not header.is_file():
        raise ValueError(f"Missing HIP 7.2.1 header: {header}")
    text = header.read_text(encoding="utf-8")
    for field, expected in (("MAJOR", "7"), ("MINOR", "2"), ("PATCH", "53211")):
        values = re.findall(rf"(?m)^[ \t]*#define[ \t]+HIP_VERSION_{field}[ \t]+(\d+)[ \t]*$", text)
        if values != [expected]:
            raise ValueError(f"Expected HIP SDK 7.2.1 in {header}")
    runtime = hip_bin / "amdhip64_7.dll"
    if not runtime.is_file() or not runtime.stat().st_size:
        raise ValueError(f"Missing or empty HIP 7.2.1 runtime: {runtime}")
    return runtime


def _loaded_runtime_path():
    """Resolve the module that imports by name will see, including a preloaded torch DLL."""
    kernel = ctypes.windll.kernel32
    handle = kernel.GetModuleHandleW
    handle.argtypes = [ctypes.c_wchar_p]
    handle.restype = ctypes.c_void_p
    module = handle("amdhip64_7.dll")
    if not module or handle("amdhip64_6.dll"):
        raise ValueError("Missing or mixed HIP runtime in worker")
    filename = kernel.GetModuleFileNameW
    filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    filename.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(32768)
    if not 0 < filename(module, buf, len(buf)) < len(buf):
        raise ValueError("Could not identify loaded HIP runtime")
    return Path(buf.value)


def load_runtime(hip_bin: Path):
    """Select the SDK before loading the encoder. No calls during CPU preflight."""
    runtime = check_sdk(hip_bin)
    hip = ctypes.WinDLL(str(runtime.resolve()))
    version = ctypes.c_int()
    if hip.hipRuntimeGetVersion(ctypes.byref(version)) or version.value != 70253211:
        raise ValueError(f"Expected HIP 7.2.1, got runtime code {version.value}")
    loaded = _loaded_runtime_path()
    if not loaded.samefile(runtime):
        raise ValueError(f"Unexpected loaded HIP runtime: {loaded}, expected {runtime}")
    return hip, version.value


def check_encoder_imports(library: Path):
    """Catch an old encoder selected through --encoder before it can create a session."""
    encoder = ctypes.CDLL(str(library.resolve()))
    get_module = ctypes.windll.kernel32.GetModuleHandleW
    get_module.argtypes = [ctypes.c_wchar_p]
    get_module.restype = ctypes.c_void_p
    if get_module("amdhip64_6.dll"):
        raise ValueError(f"HIP 6 runtime loaded with {library}. Rebuild in a fresh HIP 7.2.1 directory.")
    return encoder
