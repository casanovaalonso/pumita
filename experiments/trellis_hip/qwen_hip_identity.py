"""Resolve the physical HIP ordinal and the server's masked device in fresh processes."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from qwen_hip_sdk import load_runtime

MODEL = "AMD Radeon RX 9070 XT"


def _inventory(hip):
    count = c.c_int()
    if hip.hipGetDeviceCount(c.byref(count)) or not 1 <= count.value <= 256:
        raise RuntimeError("Cannot enumerate HIP devices")
    devices = []
    for ordinal in range(count.value):
        name, pci = c.create_string_buffer(256), c.create_string_buffer(32)
        if (hip.hipDeviceGetName(name, len(name), ordinal)
                or hip.hipDeviceGetPCIBusId(pci, len(pci), ordinal)):
            raise RuntimeError(f"Cannot identify HIP device {ordinal}")
        devices.append((name.value.decode("ascii").strip(), pci.value.decode("ascii").lower()))
    return devices


def _probe(env):
    # HIP caches its visibility mask on first use. Neither probe holds a context
    # or VRAM while the server is running. Load the launcher's verified SDK.
    try:
        output = subprocess.check_output(
            [sys.executable, "-E", "-S", "-B", str(Path(__file__).resolve())],
            env=env, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.SubprocessError as exc:
        raise RuntimeError(f"HIP identity check failed: {exc}") from exc
    devices = json.loads(output)
    if not isinstance(devices, list) or not devices:
        raise RuntimeError("Empty HIP inventory")
    for device in devices:
        if (not isinstance(device, list) or len(device) != 2 or not all(isinstance(s, str) for s in device)
                or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", device[1])):
            raise RuntimeError("Invalid HIP device or PCI address")
    return devices


def selected_pci(ordinal, env):
    if type(ordinal) is not int or not 0 <= ordinal < 256:
        raise ValueError("Invalid physical HIP device ordinal")
    masks = {"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}
    if (env.get("HIP_VISIBLE_DEVICES") != str(ordinal)
            or [k for k in env if k.upper() in masks] != ["HIP_VISIBLE_DEVICES"]):
        raise ValueError("Expected one unambiguous HIP device mask")
    unmasked = env.copy()
    del unmasked["HIP_VISIBLE_DEVICES"]
    physical = _probe(unmasked)
    if ordinal >= len(physical):
        raise RuntimeError(f"No physical HIP device {ordinal} in {len(physical)} devices")
    name, pci = physical[ordinal]
    if name != MODEL:
        raise RuntimeError(f"Expected {MODEL} at HIP device {ordinal}, found {name}")
    # ADL AdapterInfo on Windows carries no PCI domain. Never discard an
    # unverified segment or accept the same bus/device/function in two domains.
    if not pci.startswith("0000:") or sum(p[5:] == pci[5:] for _, p in physical) != 1:
        raise RuntimeError(f"Unsupported or ambiguous HIP PCI address {pci}")
    if _probe(env) != [physical[ordinal]]:
        raise RuntimeError(f"Masked HIP device 0 does not uniquely match device {ordinal} ({pci})")
    # Caldera's child_env also exports the logical GPU chosen by --gpu 0.
    # Check that the engine child and the server's discovery process agree.
    child_env = dict(env, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if _probe(child_env) != [physical[ordinal]]:
        raise RuntimeError(f"Engine and server disagree on the HIP device at {pci}")
    return pci


if __name__ == "__main__":
    runtime, _ = load_runtime(Path(os.environ["HIP_PATH"]) / "bin")
    print(json.dumps(_inventory(runtime)))
