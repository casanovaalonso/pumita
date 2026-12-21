"""Audit materialized pilot D/E products, then preserve them as lossless A0 deltas.

The archive retains references to the immutable fit, mask, capture and product
manifest. For a resumed capture supply each --previous-cost PATH SHA256
in chronological order. It never removes input files. Keep the emitted pin separately.
"""
import argparse
from dataclasses import asdict
import math
from pathlib import Path

from evaluation import capture_cost, materialize, matrix as m, overlays, product_delta
from evaluation.manifest import file_digest, write_once


def _load(path, pin):
    return materialize._json(materialize._verified(path, pin))


def _cost(chain, summary, manifest):
    # Joint process totals are used for both arms. Never estimate an E/D timing ratio from them.
    stages = [*chain, summary, manifest]
    times = [x["wall_seconds"] for x in stages]
    seconds = sum(x["device_seconds"] for x in chain)
    peaks = [x["peak_working_set_bytes"] for x in stages]
    reserved = max(x["torch_max_memory_reserved_bytes"] for x in chain)
    exports = [manifest["products"][arm]["wall_seconds"] for arm in "DE"]
    if (not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in times+exports+[seconds])
            or sum(exports) > times[-1] or not math.isfinite(sum(times))
            or not all(type(p) is int and p > 0 for p in peaks)):
        raise ValueError("Invalid joint process cost")
    return m.Cost(seconds/3600, sum(times), max(peaks), reserved)


def _arm(arm, root, parent, data, layout, inputs, metadata, cost):
    pins = inputs.pins
    config = overlays._configuration(pins, inputs.mask, arm, len(inputs.records))
    expected = dict(config, calibration_fit_sha256=pins.calibration_fit_sha256,
                    parent_sha256=m.REF["control_sha256"], bf16_sha256=m.REF["bf16_sha256"])
    positions = m._offsets(inputs.mask, layout, pins)
    source = memoryview(data).cast("B")
    bank = bytearray()
    changed = fallbacks = 0
    for i, record in enumerate(inputs.records):
        offsets = positions[3*i:3*i+3]
        original = b"".join(source[pos:pos+18] for pos in offsets)
        codes, _, fallback, delta = overlays._unit(record, inputs.mask["units"][i], arm,
                                                   expected, pins, i, original)
        bank.extend(codes)
        fallbacks += fallback
        changed += delta
    path = root/(arm+".gguf")
    if (metadata["file"] != path.name or metadata["bytes"] != m.REF["control_bytes"]
            or metadata["changed_bytes"] != changed or path.is_symlink()
            or file_digest(path) != metadata["sha256"]):
        raise ValueError(f"Unverified {arm} materialization")
    return m.AuditRun(arm, parent, m.REF["control_sha256"], path, layout, inputs.mask,
                      bank=bytes(bank), fallback_blocks=fallbacks, cost=cost,
                      searches=inputs.summary["arms"][arm]["searches"],
                      tuples=sum(row["arms"][arm]["tuples"] for row in inputs.records), **config)


def run(*, fit, summary_sha256, mask, parent, products, manifest_sha256, cost, cost_sha256, out,
        previous_cost=()):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    inputs = materialize.read_inputs(fit, summary_sha256, mask)
    s, pins = inputs.summary, inputs.pins
    manifest = _load(products/"manifest.json", manifest_sha256)
    expected = dict(schema="m05-products-v1", scope="materialization_only",
                    summary_sha256=summary_sha256, plan_sha256=materialize.PLAN,
                    parent_sha256=m.REF["control_sha256"], mask_sha256=pins.eligible_units_sha256,
                    records_sha256=s["records_sha256"], audit_sha256=s["audit_sha256"])
    if (any(manifest.get(k) != v for k, v in expected.items())
            or manifest["quality_measured"] is not False or set(manifest["products"]) != {"D", "E"}):
        raise ValueError("Wrong materialization")
    chain = capture_cost.reconcile(inputs, cost, cost_sha256, previous_cost, mask=mask)
    shared = _cost(chain, s, manifest)
    data, layout = m._open_parent(parent)
    m._layout(layout)
    runs = [_arm(a, products, parent, data, layout, inputs, manifest["products"][a], shared) for a in "DE"]
    del data
    m.check_pair(*runs, pins=pins)
    out.mkdir()
    rows = {}
    for trial in runs:
        arm = trial.arm
        item = manifest["products"][arm]
        delta = out/(arm+".delta")
        hashes = dict(parent_sha256=trial.parent_sha256, candidate_sha256=item["sha256"])
        pin = product_delta.create(parent, trial.model, out=delta, **hashes)
        product_delta.verify(parent, delta, delta_sha256=pin, **hashes)
        rows[arm] = dict(sha256=item["sha256"], bytes=item["bytes"], changed_bytes=item["changed_bytes"],
                         searches=trial.searches, tuples=trial.tuples, delta_sha256=pin,
                         delta_bytes=delta.stat().st_size)
    report = dict(schema="m05-archive-v1", seed=pins.seed, n=pins.n, rank=pins.rank,
                  scope="shared_capture_fit_and_materialization_only", quality_measured=False,
                  peak_vram_source="torch_max_memory_reserved_bytes", shared_cost=asdict(shared),
                  manifest_sha256=manifest_sha256, summary_sha256=summary_sha256, cost_sha256=cost_sha256,
                  parent_sha256=m.REF["control_sha256"], mask_sha256=pins.eligible_units_sha256,
                  products=rows)
    if len(chain) > 1:
        report.update(schema="m05-archive-v2", capture_chain=chain,
                      scope="shared_resumed_capture_fit_and_materialization_only")
    return write_once(out/"archive.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "mask", "parent", "products", "cost", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("summary-sha256", "manifest-sha256", "cost-sha256"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--previous-cost", nargs=2, action="append", default=[], metavar=("PATH", "SHA256"))
    print("archive_sha256", run(**vars(parser.parse_args())))
