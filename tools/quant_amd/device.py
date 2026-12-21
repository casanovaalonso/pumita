"""Physical adapter binding for the mixed Qwen3 validation path on Windows."""
import ctypes as C
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess


BANK_BYTES = 48 << 20
_LIMITS = dict(storage_range=BANK_BYTES, invocations=256, group_size_x=256,
               shared_bytes=25 << 10, storage_per_stage=9, storage_per_set=9,
               push_bytes=128)
_ID = dict(uuid=r"[a-f0-9]{32}", luid=r"[a-f0-9]{16}",
           pci=r"[a-f0-9]{4}:[a-f0-9]{2}:[01][a-f0-9]\.[0-7]")


@dataclass(frozen=True)
class DeviceReport:
    selector: str
    hip_index: int
    reader_name: str
    vulkan: dict
    hip_ids: dict
    reader_ids: dict


def _identity(device):
    ids = {}
    for key, pattern in _ID.items():
        value = device.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(pattern, value.lower()):
            raise ValueError(f"Invalid {key}: {value!r}")
        if key == "pci" or int(value, 16):
            ids[key] = value.lower()
    return ids


def _one(label, candidates):
    if len(candidates) != 1:
        raise ValueError(f"{label} selection missing or ambiguous ({len(candidates)} matches)")
    return candidates[0]


def _bind(label, devices, target, vulkan):
    matches = []
    for device in devices:
        identity = _identity(device)
        common = identity.keys() & target.keys()
        if not common or not all(identity[k] == target[k] for k in common):
            continue
        for key in common:
            _one(label, [v for v in vulkan if _identity(v).get(key) == target[key]])
            _one(label, [d for d in devices if _identity(d).get(key) == target[key]])
        matches.append(device)
    return _one(label, matches)


def _suitable(device):
    limits = device.get("limits", {})
    # The upload and readback heaps may also be device local on BAR systems.
    return (device.get("streaming") is True
            and type(device.get("budget_bytes")) is int
            and device["budget_bytes"] >= BANK_BYTES + 2 * (64 << 20)
            and all(type(limits.get(k)) is int and limits[k] >= n for k, n in _LIMITS.items()))


def select_device(request: str, inventory: dict) -> DeviceReport:
    """Resolve the Vulkan selector and require unique, comparable HIP and reader IDs."""
    devices = inventory["vulkan"]
    discrete = [v for v in devices if v.get("discrete") is True]
    if request in ("auto", ""):
        candidates = [v for v in discrete if _suitable(v)]
    elif request.startswith("uuid:"):
        candidates = [v for v in discrete if _identity(v).get("uuid") == request[5:].lower()]
    else:
        candidates = [v for v in discrete if v["name"] == request]
    vk = _one("Vulkan", candidates)
    if not _suitable(vk):
        raise ValueError("Insufficient Vulkan capabilities or memory budget")
    target = _identity(vk)
    if "uuid" not in target:
        raise ValueError("Cannot pin the Vulkan session without a device UUID")
    _one("UUID", [v for v in devices if _identity(v).get("uuid") == target["uuid"]])
    hip = _bind("HIP", inventory["hip"], target, devices)
    reader = _bind("reader", inventory["reader"], target, devices)
    hip_ids, reader_ids = _identity(hip), _identity(reader)
    if any(hip_ids[k] != reader_ids[k] for k in hip_ids.keys() & reader_ids.keys()):
        raise ValueError("HIP and reader report conflicting physical IDs")
    index, name = hip["index"], reader["name"]
    if type(index) is not int or index < 0 or not isinstance(name, str) or not name:
        raise ValueError("Missing HIP index or reader name")
    _one("HIP index", [d for d in inventory["hip"] if d["index"] == index])
    _one("reader name", [d for d in inventory["reader"] if d["name"] == name])
    return DeviceReport("uuid:" + target["uuid"], index, name, vk, hip_ids, reader_ids)


def _loaded_runtime(name):
    # Never load an alternative SDK from PATH. Two HIP versions can enumerate
    # completely different physical adapters at ordinal zero.
    lookup = C.WinDLL("kernel32").GetModuleHandleW
    lookup.argtypes = [C.c_wchar_p]
    lookup.restype = C.c_void_p
    handle = lookup(name)
    if not handle:
        raise RuntimeError(f"Torch HIP runtime {name} is not loaded")
    return C.CDLL(name, handle=handle)


def _hip_devices(torch):
    if not torch.version.hip:
        raise RuntimeError("Certified mode requires PyTorch ROCm")
    count = torch.cuda.device_count()
    major = int(torch.version.hip.split(".")[0])
    runtime = _loaded_runtime(f"amdhip64_{major}.dll")
    pci_id = runtime.hipDeviceGetPCIBusId
    pci_id.argtypes = [C.POINTER(C.c_char), C.c_int, C.c_int]
    pci_id.restype = C.c_int
    properties = runtime.hipGetDevicePropertiesR0600
    properties.argtypes = [C.c_void_p, C.c_int]
    properties.restype = C.c_int
    devices = []
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        buf = C.create_string_buffer(32)
        if pci_id(buf, len(buf), index):
            raise RuntimeError(f"HIP PCI query failed at index {index}")
        pci = buf.value.decode("ascii").lower()
        # HIP UUIDs on this stack encode ASCII bus IDs, unlike Vulkan UUIDs.
        expected = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
        if not re.fullmatch(_ID["pci"], pci) or pci[:-2] != expected:
            raise ValueError(f"Torch/HIP PCI mismatch: {expected} vs {pci}")
        # hipDeviceProp_tR0600 in the pinned Windows SDK starts with
        # name[256], hipUUID[16 bytes], luid[8]. Reserve aligned space for
        # the complete struct and retain embedded zeros in the binary LUID.
        storage = (C.c_uint64 * 1024)()
        if properties(storage, index):
            raise RuntimeError(f"HIP properties query failed at index {index}")
        luid = bytes(storage)[272:280]
        devices.append(dict(index=index, pci=pci, luid=luid.hex() if any(luid) else None))
    return devices


def _query(*command):
    return json.loads(subprocess.check_output(list(command)))["devices"]


def certify_device(gpu="auto") -> DeviceReport:
    """Bind the current Torch thread. Use report.selector and report.reader_name explicitly."""
    import torch

    reader = Path(os.environ["QWEN_LLAMA_BUILD"]) / "bin/qwen3_choices.exe"
    report = select_device(gpu, dict(
        vulkan=_query(os.environ["QWEN_DOCTOR"], "doctor", "--json"),
        reader=_query(reader, "--devices"),
        hip=_hip_devices(torch),
    ))
    torch.cuda.set_device(report.hip_index)
    if torch.cuda.current_device() != report.hip_index:
        raise RuntimeError("Torch failed to activate the selected HIP adapter")
    return report
