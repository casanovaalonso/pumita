"""Publish an M05 arm from independently pinned unit records. No fitting or scoring."""
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from evaluation import matrix as m
from evaluation.manifest import digest, file_digest
from tools.quant_amd.recipe import recipe_sha256

RECIPE = recipe_sha256(m.M01)
TABLE = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"


@dataclass(frozen=True)
class Product:
    """Materialization evidence only. A V03 comparison additionally needs observed costs."""
    arm: str
    parent: Path
    parent_sha256: str
    path: Path
    sha256: str
    changed_bytes: int
    records_sha256: str
    layout: dict
    mask: dict
    bank: bytes
    searches: int
    fallback_blocks: int
    tuples: int
    configuration: dict

    def audit_run(self, cost: m.Cost) -> m.AuditRun:
        if not isinstance(cost, m.Cost) or file_digest(self.path) != self.sha256:
            raise ValueError("Missing measured cost or product modified since publication")
        return m.AuditRun(self.arm, self.parent, self.parent_sha256, self.path,
                          self.layout, self.mask, bank=self.bank, searches=self.searches,
                          fallback_blocks=self.fallback_blocks, tuples=self.tuples,
                          cost=cost, **self.configuration)


def compare_products(left: Product, right: Product, *, pins: m.AuditPins,
                     left_cost: m.Cost, right_cost: m.Cost) -> None:
    """Use the V03 checker against independently retained logs, winners and costs."""
    m.check_pair(left.audit_run(left_cost), right.audit_run(right_cost), pins=pins)


def _configuration(pins, mask, arm, count):
    if not isinstance(pins, m.AuditPins) or arm not in m.METHOD["arms"][1:]:
        raise ValueError("External V03 pins and a search arm required")
    for value, key in ((pins.seed, "development_seeds"), (pins.n, "n_fit_documents"),
                       (pins.rank, "ranks")):
        if type(value) is not int or value not in m.METHOD[key]:
            raise ValueError(key)
    for value in (pins.fit_sha256, pins.draws_sha256, pins.dev_sha256,
                  pins.calibration_fit_sha256, mask["calibration"]["traces_sha256"]):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) or value == "0"*64:
            raise ValueError("Missing input digest")
    if (digest(mask) != pins.eligible_units_sha256
            or pins.dev_sha256 in (pins.fit_sha256, pins.calibration_fit_sha256)
            or (pins.n == 512 and pins.fit_sha256 != pins.calibration_fit_sha256)):
        raise ValueError("Wrong calibration, mask or dev pin")
    for entries, size in ((pins.numerical_ranks, count), (pins.winners.get(arm), count),
                          (pins.outputs.get(arm), count*3)):
        if type(entries) is not tuple or len(entries) != size:
            raise ValueError("Incomplete external V03 evidence")
    return dict(seed=pins.seed, n=pins.n, rank=pins.rank, fit_sha256=pins.fit_sha256,
                draws_sha256=pins.draws_sha256, dev_sha256=pins.dev_sha256,
                eligible_units_sha256=pins.eligible_units_sha256)


def _search_budget(record, original):
    """Count encoder targets once per bank family, not once per selector."""
    families = record["families"]
    expected = {data["bank"] for data in m.M01["algorithm"].values() if "bank" in data}
    if set(families) != expected:
        raise ValueError("Incomplete M05 bank families")
    total = 0
    for family in families.values():
        outputs = family["outputs_hex"]
        if type(outputs) is not list or len(outputs) != 3:
            raise ValueError("Incomplete M05 search log")
        blocks = []
        for i, value in enumerate(outputs):
            first = original[18*i:18*i+18]
            if value is None:
                blocks.append(first*4)
                continue
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{108}", value):
                raise ValueError("Malformed M05 encoder output")
            targets = bytes.fromhex(value)
            if any(targets[j:j+2] != first[:2] for j in (0, 18, 36)):
                raise ValueError("Inconsistent scale in search log")
            blocks.append(first + targets)
            total += 3
        if family["codes_hex"] != b"".join(blocks).hex():
            raise ValueError("Inconsistent M05 family log")
    if type(record["physical_searches"]) is not int or record["physical_searches"] != total:
        raise ValueError("Invalid M05 physical search count")


def _unit(record, unit, arm, expected, pins, index, original):
    if record["status"] == "no_signal_keep_Q":
        raise ValueError("V03 cannot audit no_signal_keep_Q")
    rank = pins.numerical_ranks[index]
    control = dict(payload_hex=original.hex(), searches=0, tuples=0, accepted=False)
    if (record["schema"] != "m05-unit-v1" or record["status"] != "scored"
            or record["table_sha256"] != TABLE or record["recipe_sha256"] != RECIPE
            or digest(record["pins"]) != digest(expected) or digest(record["unit"]) != digest(unit)
            or type(rank) is not int or not pins.rank < rank <= min(192, pins.n)
            or type(record["numerical_rank"]) is not int or record["numerical_rank"] != rank
            or type(record["payload_bytes"]) is not int or record["payload_bytes"] != 54
            or digest(record["signs"]) != digest((1, -1, 1))
            or digest(record["arms"]["A0"]) != digest(control)):
        raise ValueError(f"Unmatched M05 unit {index}")
    _search_budget(record, original)
    family = m.M01["algorithm"][arm]["bank"]
    run = record["arms"][arm]
    bank = record["families"][family]
    winners = pins.winners[arm][index]
    outputs = pins.outputs[arm][3*index:3*index+3]
    if (type(winners) is not tuple or len(winners) != 3
            or any(type(i) is not int or not 0 <= i < 4 for i in winners)
            or any(x is not None and (type(x) is not bytes or len(x) != 54) for x in outputs)):
        raise ValueError("Invalid external triple")
    blocks = []
    selected = []
    for i, output in enumerate(outputs):
        first = original[18*i:18*i+18]
        block = first + (first*3 if output is None else output)
        codes = [block[k:k+18] for k in range(0, 72, 18)]
        chosen = codes[winners[i]]
        if codes.index(chosen) != winners[i] or any(c[:2] != first[:2] for c in codes):
            raise ValueError("Scale change or noncanonical tie")
        blocks.append(block)
        selected.append(chosen)
    codes = b"".join(blocks)
    payload = b"".join(selected)
    if (bank["codes_hex"] != codes.hex()
            or bank["outputs_hex"] != [None if x is None else x.hex() for x in outputs]):
        raise ValueError("Bank differs from independent encoder log")
    costs = run["costs"]
    slot = 16*winners[0] + 4*winners[1] + winners[2]
    if (type(run["cost"]) not in (int, float) or len(costs) != 64
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in costs)
            or min(range(64), key=costs.__getitem__) != slot or run["cost"] != costs[slot]):
        raise ValueError("Winner differs from exhaustive M05 costs")
    fallback = outputs.count(None)
    fields = dict(family=family, indices=winners, rank=pins.rank, candidate_count=4,
                  scale_hash=sha256(b"".join(original[j:j+2] for j in (0, 18, 36))).hexdigest(),
                  evaluations=64, tuples=64, searches=3*(3-fallback), fallback_blocks=fallback,
                  prefix_hash=pins.draws_sha256, mask_hash=pins.eligible_units_sha256,
                  accepted=payload != original, payload_hex=payload.hex(),
                  changed_bytes=sum(a != b for a, b in zip(original, payload)))
    if digest({key: run[key] for key in fields}) != digest(fields):
        raise ValueError(f"Invalid {arm} run at unit {index}")
    return codes, selected, fallback, fields["changed_bytes"]


def _publish(source, changes, destination):
    """Read the A0 mapping sequentially, replacing only the validated code bytes."""
    before, after = sha256(), sha256()
    temp = NamedTemporaryFile(dir=destination.parent, suffix=".partial", delete=False)
    path = Path(temp.name)
    renamed = False
    identity = os.fstat(temp.fileno())
    try:
        with temp:
            start = 0
            for pos, payload in sorted(changes) + [(len(source), b"")]:
                for i in range(start, pos, 1 << 20):
                    chunk = source[i:min(i+(1 << 20), pos)]
                    before.update(chunk)
                    after.update(chunk)
                    temp.write(chunk)
                start = pos + len(payload)
                before.update(source[pos:start])
                after.update(payload)
                temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
        if before.hexdigest() != m.REF["control_sha256"]:
            raise ValueError("A0 changed during copy")
        if path.stat().st_size != len(source) or file_digest(path) != after.hexdigest():
            raise ValueError("Failed output readback")
        # Windows rename fails if the destination exists. POSIX rename can
        # overwrite, so publish with an exclusive hard link on those systems.
        if os.name == "nt":
            os.rename(path, destination)
            renamed = True
        else:
            os.link(path, destination)
        if (not os.path.samestat(identity, destination.lstat())
                or file_digest(destination) != after.hexdigest()
                or not os.path.samestat(identity, destination.lstat())):
            raise ValueError("Published file changed during publication")
        return after.hexdigest()
    finally:
        if not renamed:
            try:
                if os.path.samestat(identity, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass


def materialize(parent: Path, mask: dict, records, arm: str, destination: Path,
                *, pins: m.AuditPins) -> Product:
    """Apply 160 UnitStudy.record() entries in M04 order to a new local file."""
    parent, destination = Path(parent).absolute(), Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    records = tuple(records)
    count = len(m.METHOD["pilot_layers"])*m.METHOD["pilot_units_per_layer"]
    if len(records) != count:
        raise ValueError("Incomplete pilot records")
    try:
        config = _configuration(pins, mask, arm, count)
        expected = dict(config, calibration_fit_sha256=pins.calibration_fit_sha256,
                        parent_sha256=m.REF["control_sha256"], bf16_sha256=m.REF["bf16_sha256"])
        data, layout = m._open_parent(parent)
        source = memoryview(data).cast("B")
        if len(source) != m.REF["control_bytes"] or sha256(source).hexdigest() != expected["parent_sha256"]:
            raise ValueError("Unverified A0")
        m._layout(layout)
        offsets = m._offsets(mask, layout, pins)
        changes, banks = [], []
        fallbacks = changed = 0
        for index, record in enumerate(records):
            positions = offsets[3*index:3*index+3]
            original = b"".join(source[pos:pos+18] for pos in positions)
            codes, selected, fallback, delta = _unit(record, mask["units"][index], arm,
                                                      expected, pins, index, original)
            changes.extend((pos+2, code[2:]) for pos, code in zip(positions, selected, strict=True))
            banks.append(codes)
            fallbacks += fallback
            changed += delta
        records_hash = digest(records)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed M04/M05 evidence") from exc
    result = _publish(source, changes, destination)
    return Product(arm, parent, expected["parent_sha256"], destination, result,
                   changed, records_hash, layout, mask, b"".join(banks),
                   3*(len(offsets)-fallbacks), fallbacks, count*64, config)
