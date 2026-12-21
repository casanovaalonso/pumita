"""Prevalidate one N16/r8 cell from external pins, without exporting any GGUF.

The recorded costs are checked for a canonical minimum, not recomputed from
gradients. The archive authenticates D/E identities, not the other six arms.
"""

import argparse
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import materialize, matrix as m, seed_report
from evaluation.manifest import write_once


_TRIPLES = tuple(product(range(4), repeat=3))


def _arm(inputs, arm, blocks):
    """Select from the independent encoder log, never from the export payload."""
    pins = inputs.pins
    family = m.M01["algorithm"][arm]["bank"]
    outputs = pins.outputs[arm]
    selected, counts = [], []
    bank = sha256()
    for i, record in enumerate(inputs.records):
        winner = pins.winners[arm][i]
        run = record["arms"][arm]
        costs = run["costs"]
        if (len(costs) != 64 or not all(type(c) in (float, int) and math.isfinite(c) for c in costs)
                or min(zip(costs, _TRIPLES)) != (run["cost"], winner)):
            raise ValueError(f"{arm} unit {i}: not the first minimum")
        codes = bytearray()
        changed = []
        for j, index in enumerate(winner):
            k = 3*i + j
            original, proposals = blocks[k], outputs[k]
            choices = [original] * 4 if proposals is None else [
                original, proposals[:18], proposals[18:36], proposals[36:]]
            if (not 0 < int.from_bytes(original[:2], "little") < 0x7c00
                    or any(len(c) != 18 or c[:2] != original[:2] for c in choices)
                    or choices.index(choices[index]) != index):
                raise ValueError(f"{arm} block {k}: invalid scale or duplicate winner")
            codes.extend(b"".join(choices))
            selected.append(choices[index])
            changed.append(sum(a != b for a, b in zip(original, choices[index], strict=True)))
        if (codes.hex() != record["families"][family]["codes_hex"]
                or b"".join(selected[-3:]).hex() != run["payload_hex"]
                or sum(changed) != run["changed_bytes"]):
            raise ValueError(f"{arm} unit {i}: bank or selection differs from A0 and audit")
        bank.update(codes)
        counts.append(changed)

    fallbacks = outputs.count(None)
    searches = 3 * (len(blocks) - fallbacks)
    if searches != inputs.summary["arms"][arm]["searches"]:
        raise ValueError(f"{arm}: wrong search count")
    return selected, dict(bank_family=family, bank_codes_sha256=bank.hexdigest(),
                          bytes=m.REF["control_bytes"], searches=searches,
                          tuples=len(counts)*64, fallback_blocks=fallbacks,
                          changed_bytes=sum(map(sum, counts)),
                          changed_blocks=sum(bool(n) for row in counts for n in row),
                          changed_triples=sum(map(any, counts)), changed_bytes_by_triple=counts)


def _fingerprints(parent, offsets, blocks, replacements):
    """One bounded sequential replay, hashing all unmodified bytes including padding."""
    hashes = {arm: sha256() for arm in replacements}
    control = sha256()
    with parent.open("rb") as source:
        def common(end):
            gap = end - source.tell()
            if gap < 0:
                raise ValueError("overlapping or out-of-range block")
            while gap:
                chunk = source.read(min(gap, 4 << 20))
                if not chunk:
                    raise ValueError("truncated A0")
                control.update(chunk)
                for h in hashes.values():
                    h.update(chunk)
                gap -= len(chunk)

        for k in sorted(range(len(offsets)), key=offsets.__getitem__):
            common(offsets[k])
            original = source.read(18)
            if original != blocks[k]:
                raise ValueError("A0 changed inside mask")
            control.update(original)
            for arm, h in hashes.items():
                h.update(replacements[arm][k])
        common(m.REF["control_bytes"])
        if source.read(1) or control.hexdigest() != m.REF["control_sha256"]:
            raise ValueError("A0 size or hash mismatch")
    return {arm: h.hexdigest() for arm, h in hashes.items()}


def run(*, fit, summary_sha256, mask, parent, archive, archive_sha256, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    inputs = materialize.read_inputs(fit, summary_sha256, mask)
    pins, summary = inputs.pins, inputs.summary
    evidence = materialize._json(materialize._verified(archive, archive_sha256))
    if (pins.n != 16 or pins.rank != 8 or evidence["summary_sha256"] != summary_sha256
            or evidence["mask_sha256"] != pins.eligible_units_sha256 or evidence["seed"] != pins.seed):
        raise ValueError("archive does not match N16/r8 fit")
    data, layout = m._open_parent(parent)
    m._layout(layout)
    offsets = m._offsets(inputs.mask, layout, pins)
    if len(data) != m.REF["control_bytes"] or len(offsets) != 3 * len(inputs.records):
        raise ValueError("invalid A0 or mask length")
    blocks = [bytes(data[pos:pos+18]) for pos in offsets]
    del data

    replacements, rows, families = {}, {}, {}
    for arm in materialize.ARMS:
        replacements[arm], row = _arm(inputs, arm, blocks)
        rows[arm] = row
        family = row["bank_family"]
        if family in families:
            other = families[family]
            if (rows[other]["bank_codes_sha256"] != row["bank_codes_sha256"]
                    or pins.outputs[other] != pins.outputs[arm]):
                raise ValueError("different banks or searches within a family")
        families[family] = arm
    physical = sum(rows[a]["searches"] for a in families.values())
    if physical != summary["physical_searches"]:
        raise ValueError("physical search count mismatch")
    hashes = _fingerprints(parent, offsets, blocks, replacements)
    for arm, pin in hashes.items():
        rows[arm]["sha256"] = pin
    seed_report._archive(evidence, pins.seed, pins.eligible_units_sha256,
                         {a.lower(): hashes[a] for a in "DE"})
    for arm in "DE":
        if any(rows[arm][k] != evidence["products"][arm][k]
               for k in ("bytes", "changed_bytes", "tuples", "searches")):
            raise ValueError(f"{arm}: archive totals differ")
    report = dict(schema="v03-pilot-products-v1", scope="theoretical_product_prevalidation_only",
                  materialized=False, quality_measured=False, seed=pins.seed, n=pins.n, rank=pins.rank,
                  parent_sha256=m.REF["control_sha256"], mask_sha256=pins.eligible_units_sha256,
                  summary_sha256=summary_sha256, archive_sha256=archive_sha256,
                  records_sha256=summary["records_sha256"], audit_sha256=summary["audit_sha256"],
                  archive_matches=["D", "E"], physical_searches=physical,
                  block_order=m.METHOD["projections"], triple_order="mask.units", products=rows)
    return write_once(out, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "mask", "parent", "archive", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("summary-sha256", "archive-sha256"):
        parser.add_argument("--"+name, required=True)
    print("pilot_products_sha256", run(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
