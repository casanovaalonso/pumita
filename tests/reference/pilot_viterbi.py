"""M04 fixed-scale Vulkan search check on the first unit of each pilot layer."""
import argparse
import ctypes
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

from dispatch import decode_kernel, optimal, verify_paths

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT)]
from evaluation.development import load_view
from evaluation.manifest import digest, file_digest, write_once
from quant_amd import candidates
from quant_amd.ablation import build_families
from quant_amd.device import certify_device
from quant_amd.model import PROJS
from quant_amd.pilot_capture import load_capture
from quant_amd.pilot_weights import extract, open_models
from quant_amd.recipe import development_recipe, recipe_sha256
from quant_amd.study import StudyPins, TABLE, study_unit
from quant_amd.units import LAYERS
from qwen3_trellis import init_device, levels


INDICES = (0, 32, 64, 96, 128)
N, SEED, RANK = 16, 11, 8


def binaries(dll):
    # inference.cpp constructs the kernel path from the compiled MOE_SHADER
    # constant, which can point outside the directory holding the DLL.
    data = dll.read_bytes()
    paths = set(re.findall(rb"(?:[a-zA-Z]:)?[/\\][^\x00\r\n:]*?[/\\]smoke\.spv\x00", data))
    if len(paths) != 1:
        raise ValueError("Missing or ambiguous compiled shader directory")
    path = Path(paths.pop()[:-1].decode("utf-8"))
    if not path.is_absolute():
        raise ValueError("Expected an absolute MOE_SHADER path")
    shader = path.with_name("trellis_viterbi.spv")
    return {dll.name: sha256(data).hexdigest(), shader.name: file_digest(shader)}


def _loaded_path(lib):
    get_name = ctypes.windll.kernel32.GetModuleFileNameW
    get_name.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_name.restype = ctypes.c_uint32
    name = ctypes.create_unicode_buffer(32768)
    if not 0 < get_name(lib._handle, name, len(name)) < len(name):
        raise OSError("Cannot identify loaded Vulkan DLL")
    return Path(name.value).resolve(strict=True)


def _sources():
    files = [Path(__file__), Path(__file__).with_name("dispatch.py"), Path(__file__).with_name("trellis.py"),
             ROOT/"shaders/trellis_viterbi.comp", ROOT/"src/inference.cpp",
             *(ROOT/"tools"/(k+".py") for k in ("amd_q2", "qwen3_ldlq", "qwen3_trellis", "vk_engine")),
             *(ROOT/"tools/quant_amd"/(k+".py") for k in
               ("ablation", "candidates", "device", "model", "pilot_capture", "pilot_weights",
                "recipe", "study", "units", "curvature", "rerank"))]
    return {p.name: file_digest(p) for p in files}


def _exact_cost(x, d, packed, table):
    # Both LUT and scale are binary floats. Their FP32 x FP16 product
    # fits exactly in FP64. Subtract, square and accumulate as rationals.
    values = decode_kernel(packed, table.astype("f8"))[0]
    return sum(Fraction(float(w)) * (Fraction(float(a))-Fraction(float(b)))**2
               for a, b, w in zip(x, values, d, strict=True))


def compare(x, d, scale, table, cpu, actual):
    """Distinguish matching paths, verified ties and mere numerical proximity."""
    costs, paths = optimal(x, [scale]*3, d, table)
    verify_paths(cpu, x, d, table, costs, paths)
    y = decode_kernel(actual, table.astype("f8"))
    replay = np.cumsum((x-y)**2*d, axis=1)[:, -1]
    decoded = decode_kernel(actual, table).astype("f8")
    decoded_costs = ((x-decoded)**2*d).sum(axis=1)
    results = []
    for i in range(3):
        part = slice(i, i+1)
        same_scale = np.array_equal(cpu[i, :2], actual[i, :2])
        same_path = np.array_equal(cpu[i, 2:], actual[i, 2:])
        verified = True
        try:
            verify_paths(actual[part], x[part], d, table, costs[part], paths[part])
        except AssertionError:
            verified = False
        exact_delta = Fraction(0)
        if not np.array_equal(cpu[i], paths[i]):
            if _exact_cost(x[i], d, cpu[part], table) != _exact_cost(x[i], d, paths[part], table):
                raise AssertionError("CPU and explicit DP differ beyond FP64 precision")
        if not (same_scale and same_path):
            exact_delta = (_exact_cost(x[i], d, actual[part], table)
                           - _exact_cost(x[i], d, cpu[part], table))
            verified = verified and exact_delta == 0
        results.append(dict(scale_equal=same_scale, path_equal=same_path,
                            cost_equal=exact_delta == 0, exact_delta=str(exact_delta),
                            cost_close=bool(np.isclose(decoded_costs[i], costs[i], rtol=2e-6, atol=1e-6)),
                            verified=verified, proved_tie=verified and not same_path,
                            optimum=float(costs[i]), vulkan_cost=float(replay[i]),
                            decoded_cost=float(decoded_costs[i])))
    return results


def contrast(candidate, g, x, cpu, device):
    """Tap actual FP32 targets at the production encoder boundary."""
    if device is None:
        raise ValueError("A Vulkan session is required")
    pending = []
    records = []
    encode = candidates._encode

    def tap(targets, d, scale, table, session):
        if session is not device or pending:
            raise ValueError("Unexpected search invocation")
        pending.append((targets.copy(), d.copy(), scale))
        np.testing.assert_array_equal(table, candidate.table)
        return encode(targets, d, scale, table, session)

    def submitted(family, block, proposals):
        if proposals is None or not pending or cpu[family].fallbacks[block]:
            raise ValueError("Expected three physical proposals per block")
        targets, d, scale = pending.pop()
        np.testing.assert_array_equal(d, candidate.diagonal[block])
        np.testing.assert_array_equal(np.float16(scale).tobytes(), candidate.original[block, :2].tobytes())
        actual = np.frombuffer(proposals, dtype="u1").reshape(3, 18)
        baseline = cpu[family].codes[block, 1:]
        values = compare(targets, d, scale, candidate.table, baseline, actual)
        for slot, row in enumerate(values, 1):
            records.append(dict(family=family, projection=PROJS[block], slot=slot,
                                target_sha256=sha256(targets[slot-1].tobytes()).hexdigest(), **row))

    with patch.object(candidates, "_encode", tap):
        vulkan = build_families(candidate, g, x, cpu.seed, device=device, on_search=submitted)
    keys = {(r["family"], r["projection"], r["slot"]) for r in records}
    expected = {(f, p, k) for f in cpu for p in PROJS for k in (1, 2, 3)}
    if keys != expected or len(records) != 36 or pending:
        raise ValueError("Incomplete pilot coverage")
    for f in cpu:
        np.testing.assert_array_equal(vulkan[f].codes[:, 0], candidate.original)
    return records


def run(*, view, mask, mask_sha256, capture, index_sha256, teacher, parent, out, gpu):
    if out.exists():
        raise FileExistsError(out)
    sources = _sources()
    data = load_view(view)
    pilot = load_capture(view=data, mask=mask, mask_sha256=mask_sha256, seed=SEED, n=N,
                         out=capture, index_sha256=index_sha256)
    recipe = development_recipe()
    ref = recipe["local_reference"]
    pins = StudyPins(seed=SEED, n=N, rank=RANK, fit_sha256=digest(data["fit"][:N]),
                     draws_sha256=pilot.prefix_hash(N), calibration_fit_sha256=digest(data["fit"]),
                     eligible_units_sha256=mask_sha256, parent_sha256=ref["control_sha256"],
                     bf16_sha256=ref["bf16_sha256"], dev_sha256=digest(data["dev"]))
    pins.check(pilot)
    if len(pilot.units) != 160 or tuple(pilot.units[i].layer for i in INDICES) != LAYERS:
        raise ValueError("Invalid pilot layer order")
    bf, a0 = open_models(teacher, parent)
    table = levels()
    if sha256(table.tobytes()).hexdigest() != TABLE:
        raise ValueError("Unregistered lookup table")
    np.testing.assert_array_equal(a0.table.numpy(), table)
    prepared = []
    for i in INDICES:
        unit = pilot.units[i]
        g = pilot.matrix(unit, N)
        candidate = extract(bf.tensors, a0.tensors, unit, g, table, RANK)
        cpu = study_unit(unit, candidate, pilot, pins=pins)
        if not cpu.banks:
            raise ValueError("No predictive signal for the selected pilot")
        prepared.append((i, candidate, g, pilot.activations(unit, N), cpu))

    dll = Path(os.environ.get("QWEN_NANO_DLL", ROOT/"build/Release/nano_vulkan.dll")).resolve(strict=True)
    artifacts = binaries(dll)
    report = certify_device(gpu)
    dev = init_device(gpu=report.selector)
    records = []
    try:
        if _loaded_path(dev.lib) != dll:
            raise ValueError("Unexpected loaded DLL")
        np.testing.assert_array_equal(dev.read(0, 4096, "<u4"), table.view("<u4"))
        for i, candidate, g, x, cpu in prepared:
            checks = contrast(candidate, g, x, cpu.banks, dev)
            records.append(dict(index=i, unit=asdict(cpu.unit), stream_seed=cpu.banks.seed,
                                source_rows_sha256=cpu.source_rows_sha256,
                                diagonal_sha256=cpu.diagonal_sha256, searches=checks))
        np.testing.assert_array_equal(dev.read(0, 4096, "<u4"), table.view("<u4"))
    finally:
        dev.close()
    rows = [r for unit in records for r in unit["searches"]]
    counts = {key: sum(r[key] for r in rows) for key in
              ("scale_equal", "path_equal", "cost_equal", "cost_close", "proved_tie", "verified")}
    passed = counts["verified"] == len(rows) == 180
    if sources != _sources() or artifacts != binaries(dll) or sha256(levels().tobytes()).hexdigest() != TABLE:
        raise ValueError("Sources, Vulkan artifacts or LUT changed during pilot")
    result = dict(schema="pilot-viterbi-v1", passed=passed, pins=asdict(pins),
                  recipe_sha256=recipe_sha256(recipe), index_sha256=index_sha256,
                  table_sha256=TABLE, device=asdict(report), searches=len(rows), counts=counts,
                  units=records, sources=sources, binaries=artifacts)
    print("counts", counts, "sha256", write_once(out, result))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "mask", "capture", "teacher", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--gpu", default="auto")
    if not run(**vars(parser.parse_args())):
        raise SystemExit("Vulkan search failed the explicit DP comparison")
