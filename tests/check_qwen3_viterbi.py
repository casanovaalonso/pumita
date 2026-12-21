"""P03 dispatch checks. The default requires certified physical GPU identity."""

import argparse
from contextlib import contextmanager
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np


from reference.dispatch import beam_cpu, decode_kernel, ldlq_cpu, optimal, verify_paths, weighted_gram
from reference.trellis import read_levels, transform
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen3_trellis import init_device, gguf, LLAMA_SOURCE, levels


@contextmanager
def stage(label):
    start = perf_counter()
    yield
    print(f"{label} wall_ms={(perf_counter()-start)*1000:.3f}", flush=True)


def controls(table):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(129, 64)).astype("f4")
    x[0] = 0
    d = rng.uniform(0.01, 2, 64).astype("f4")
    d[7] = 0
    weights = rng.integers(-32, 33, size=(11, 128)).astype("f4")/32
    weights[1] = 0
    ldlq = ldlq_cpu(weights, table)
    for target, costs, expected in ldlq:
        verify_paths(expected, target, np.ones(64), table, costs, expected)
    # Positive scale and zero final importance make all terminal symbols tie.
    tie = d.copy()
    tie[-1] = 0
    costs, expected = optimal(x[1:2], [1.], tie, table)
    alternate = expected.copy()
    alternate[0, -1] ^= 64
    verify_paths(alternate, x[1:2], tie, table, costs, expected)
    for name, column in (("scale", 0), ("path", 2)):
        broken = expected.copy()
        broken[0, column] ^= 1
        try:
            verify_paths(broken, x[1:2], tie, table, costs, expected)
        except AssertionError:
            print("detected", name)
        else:
            raise AssertionError(f"Missed {name} mutation")
    if np.array_equal(beam_cpu(transform(weights)[:, :64], np.ones(64), table)[:, :2],
                      ldlq[0][2][:, :2]):
        raise AssertionError("Fixture insensitive to missing LDLQ feedback")
    print("detected missing feedback")
    return x, d, weights, ldlq, tie, costs, expected


def weighted_controls(weights, cpu):
    gram, diagonals = weighted_gram()
    reference = ldlq_cpu(weights, cpu, diagonals)
    for j, (values, costs, paths) in enumerate(reference):
        verify_paths(paths, values, diagonals[j], cpu, costs, paths)
        for mutation, wrong in (("unit", np.ones(64)), ("swapped", diagonals[1-j])):
            scales = beam_cpu(values, wrong, cpu)[:, :2]
            changed = np.any(scales != paths[:, :2], axis=1).sum()
            if not changed:
                raise AssertionError(f"Missed {mutation} diagonal in block {j}")
            print(f"detected {mutation} diagonal block={j} changed_scales={changed}")
    return gram, diagonals, reference


def check(pilot=False, cpu_only=False):
    cpu = read_levels((LLAMA_SOURCE/"ggml/src/trellis2-table.inc").read_bytes())
    np.testing.assert_array_equal(levels(), cpu)
    with stage("reference CPU"):
        x, d, weights, ldlq, tie, costs, expected = controls(cpu)
        weighted, importance, solutions = weighted_controls(weights, cpu)
    if cpu_only:
        print("CPU controls only. GPU dispatch untested.")
        return

    import torch
    from qwen3_ldlq import project, viterbi, unpack, encode_rows, factor
    if pilot:
        print("PILOT ONLY. Physical GPU identity NOT certified.", flush=True)
        dev = init_device()
    else:
        from quant_amd.device import certify_device
        report = certify_device(os.environ.get("QWEN_DEVICE", "auto"))
        print(report.selector, "HIP", report.hip_index, report.hip_ids, report.reader_name,
              report.reader_ids, flush=True)
        reader = Path(os.environ["QWEN_LLAMA_BUILD"]) / "bin/qwen3_choices.exe"
        identity = next(f"{k}:{report.reader_ids[k]}" for k in ("luid", "pci")
                        if k in report.reader_ids and report.vulkan.get(k) == report.reader_ids[k])
        for scalar in (False, True):
            env = os.environ.copy()
            env.pop("GGML_VK_TRELLIS2_SCALAR", None)
            if scalar:
                env["GGML_VK_TRELLIS2_SCALAR"] = "1"
            with stage(f"reader matmul force_scalar={scalar}"):
                subprocess.run([reader, "--check-matmul", report.reader_name, identity], env=env, check=True)
        dev = init_device(gpu=report.selector)
    try:
        print("gguf:", gguf.__file__, "Vulkan:", dev.lib._name, flush=True)
        table = torch.from_numpy(cpu).to("cuda")
        target = torch.tensor(x, device="cuda")
        with stage("beam 129"):
            beam, old = project(dev, target, d, table)
            torch.cuda.synchronize()
        with stage("beam + Viterbi 129"):
            raw, new = project(dev, target, d, table, exact=True)
            torch.cuda.synchronize()
        np.testing.assert_array_equal(beam, beam_cpu(x, d, cpu))
        np.testing.assert_array_equal(raw[:, :2], beam[:, :2])
        np.testing.assert_array_equal(new.cpu().numpy(), decode_kernel(raw, cpu))

        def loss(y):
            return ((x - y.cpu().numpy()) ** 2 * d).sum(1)

        np.testing.assert_array_less(loss(new), loss(old) + 1e-4)
        scales = raw[:, :2].copy().view("<f2").ravel()
        with stage("CPU DP 129"):
            optimum, paths = optimal(x, scales, d, cpu)
            verify_paths(raw, x, d, cpu, optimum, paths)
        with stage("terminal tie"):
            tied = viterbi(dev, x[1:2], tie, [1.])
            verify_paths(tied, x[1:2], tie, cpu, costs, expected)

        with stage("LDLQ nonuniform factor + encode rows=11 blocks=22"):
            lower, diag = factor(weighted, damping=3.)
            np.testing.assert_allclose(lower[0, 64:].cpu().numpy(), np.eye(64)/16, rtol=2e-6)
            np.testing.assert_array_equal(diag, importance)
            out = encode_rows(dev, weights, table, lower, diag, exact=True)
        for j, (values, best, reference) in enumerate(solutions):
            verify_paths(out[:, 18*j:18*(j+1)], values, importance[j], cpu, best, reference)

        gram = np.eye(128, dtype="f4")
        gram[64:, :64] = gram[:64, 64:] = np.eye(64)/4
        with stage("LDLQ factor"):
            lower, diag = factor(gram, damping=3.)
            np.testing.assert_allclose(lower[0, 64:].cpu().numpy(), np.eye(64)/16)
            np.testing.assert_allclose(diag, 1.)
        for n in (1, 63, 64, 65, 129, 4095, 4096, 4097):
            # Reuse solved CPU rows in shuffled order to cover every output.
            rng = np.random.default_rng(n)
            idx = rng.integers(0, len(x), n)
            idx[-1] = 1
            rows = rng.integers(0, len(weights), n)
            rows[-1] = 0
            data = weights[rows]
            for source in ([x[idx], data] if n == 129 else [x[idx]]):
                cols = source.shape[1]
                with stage(f"H64 groups={cols//64}x{n}"):
                    dev.up[:source.nbytes] = memoryview(source).cast('B')
                    dev.send(4096, source.nbytes)
                    dst = 4096+source.size
                    dev.run('engine_h64', cols//64, n, 4096, dst, cols)
                    rotated = dev.read(dst, source.size).reshape(source.shape)
                np.testing.assert_allclose(rotated, transform(source), atol=1e-6, rtol=2e-6)
            tiles = [min(n-start, 4096) for start in range(0, n, 4096)]
            with stage(f"Viterbi blocks={n} tiles={tiles}"):
                packed = viterbi(dev, x[idx], d, scales[idx])
            verify_paths(packed, x[idx], d, cpu, optimum[idx], paths[idx])
            with stage(f"LDLQ rows={n} blocks=2x{n} beam_groups={(n+63)//64} per column"):
                out = encode_rows(dev, data, table, lower, diag, exact=True)
            with stage(f"unpack blocks={2*n}"):
                decoded = unpack(out.reshape(-1, 18), table).cpu().numpy()
            np.testing.assert_array_equal(decoded, decode_kernel(out.reshape(-1, 18), cpu))
            for blocks, (values, best, reference) in zip(np.split(out, 2, axis=1), ldlq, strict=True):
                verify_paths(blocks, values[rows], np.ones(64), cpu, best[rows], reference[rows])
        print("Viterbi passed. Weighted SSE beam / exact:", loss(old).sum(), loss(new).sum())
    finally:
        dev.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot", action="store_true", help="explicitly skip identity certification")
    modes.add_argument("--cpu-only", action="store_true", help="check the oracle without GPU access")
    check(**vars(parser.parse_args()))
