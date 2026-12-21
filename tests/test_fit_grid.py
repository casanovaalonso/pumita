"""M05 grid replay from entirely synthetic capture files and CPU selector logs."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evaluation.manifest import digest, file_digest, write_once
if __package__:
    from . import test_materialize
else:
    import test_materialize

# Other suites load tools/reference.py under the top-level name reference.
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
try:
    import fit_grid as grid
finally:
    sys.path.pop(0)


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return file_digest(path)


def hashed(a):
    return sha256(a.tobytes()).hexdigest()


class FitGrid(TestCase):
    def setUp(self):
        fake = test_materialize.Materialize()
        self.addCleanup(fake.doCleanups)
        fake.setUp()
        self.enterContext(patch.object(grid.mat, "COUNT", 1))
        self.enterContext(patch.object(grid.mat.development, "catalog", return_value=dict(
            status="approved_for_evaluation", approved_view_sha256="d"*64,
            hashes=dict(fit="b"*64, dev="e"*64))))
        self.mask = fake.mask
        self.root = self.mask.parent
        mask = json.loads((self.mask/"units.json").read_bytes())
        mask["units"] = mask["units"][:1]
        self.unit = mask["units"][0]
        pin = save(self.mask/"units.json", mask)
        self.pins = dict(mask_sha256=pin, seeds={})
        self.path = self.root/"pins.json"
        self.out = self.root/"out.json"
        self.record = json.loads((fake.fit/"records.jsonl").read_bytes().splitlines()[0])
        self.audit = json.loads((fake.fit/"audit.json").read_bytes())[:1]
        self.summary = fake.summary
        self.summary["arms"]["E"].update(accepted=1, changed_weights=1)
        for r in self.summary["arms"].values():
            r["searches"] //= 160
        self.summary.update(physical_searches=24, wall_seconds=1., peak_working_set_bytes=100,
                            torch="synthetic", numpy=np.__version__, openblas_num_threads="1")
        for seed in (11, 29, 47):
            self.make_seed(seed)

    def make_seed(self, seed):
        root = self.root/f"m05-pilot-{seed}-64-21"
        root.mkdir()
        mask = self.pins["mask_sha256"]
        pins = self.pins["seeds"][str(seed)] = dict(summaries={})
        device = dict(selector="synthetic")
        run = write_once(root/"run.json", dict(seed=seed, mask_sha256=mask,
            m04_sha256=digest("m04"), teacher=grid.mat.m.REF["bf16_sha256"], fit_sha256="b"*64,
            x="last_causal_token_H64", torch="synthetic", numpy=np.__version__, device=device,
            sources={"pilot_capture.py": "a"*64}))
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(64, 192))
        x = rng.normal(size=(64, 192))
        x[:, 64:128] = x[:, :64]
        # A known rank boundary exercises both usable and omitted cells.
        x[:, 32:64] = x[:, 96:128] = 0
        draws, shards = [], {}
        for j in range(8):
            stream = seed + (j << 33)
            sample = np.random.default_rng(stream)
            group = []
            for i in range(8):
                position = int(sample.integers(128,255))
                group.append(dict(document_id=f"secret-{j}-{i}", label=i, weight=.125,
                                  position=position, prefix_sha256=digest([position,j,i])))
                sample.random()
            draws.extend(group)
            values = g[8*j:8*j+8].reshape(8,3,64).transpose(1,0,2).copy()
            activation = x[None,8*j:8*j+8]
            meta = dict(context=dict(run=run, seed=stream, units=[self.unit], documents=digest(j)),
                        draws=group, values_sha256=hashed(values), activations_sha256=hashed(activation))
            path = root/f"fit-{j:03}.npz"
            np.savez(path, values=values, activations=activation, metadata=json.dumps(meta), checksum=digest(meta))
            shards[path.name] = file_digest(path)
            if j in (1,7):
                n = len(draws)
                draw = digest(dict(seed=seed, draws=[dict(d, weight=1/n) for d in draws]))
                idx = dict(n=n, run_sha256=run, fit_sha256=digest(n), draws_sha256=draw, shards=shards)
                pins[f"index_{n:03}"] = write_once(root/f"index-{n:03}.json", idx)
        pins["cost"] = "cost-"+"a"*32+".json"
        pins["cost_sha256"] = write_once(root/pins["cost"], dict(n=64, seed=seed, resumed=True,
            index_sha256=pins["index_064"], cached_shards=2, captured_shards=6, wall_seconds=10.,
            device_seconds=9., device=device, torch_max_memory_reserved_bytes=100,
            torch_max_memory_allocated_bytes=90, peak_working_set_bytes=120))
        for rank in (8,16,32):
            cell = self.root/f"m05-cell-{seed}-64-{rank}-21"
            cell.mkdir()
            s = deepcopy(self.summary)
            s["pins"].update(seed=seed, n=64, rank=rank, draws_sha256=draw,
                             eligible_units_sha256=mask, fit_sha256=digest(64))
            s.update(index_sha256=pins["index_064"], numerical_ranks=[64],
                     block_ranks=[dict(predictive=[64]*3, activation=[32,32,64])])
            if rank == 32:
                s.update(status="omitted_rank", deficient_units=[0], materializable=False)
                for k in ("records_sha256","audit_sha256","arms","physical_searches","wall_seconds",
                          "peak_working_set_bytes","no_signal_keep_q"):
                    del s[k]
            else:
                r = deepcopy(self.record)
                r.update(pins=s["pins"], numerical_rank=64, diagonal_sha256=digest(seed),
                         source_rows_sha256=digest("original"))
                for name, family in r["families"].items():
                    family["removed_ranks"] = [0]*3 if name=="direct" else [rank,rank,0]
                for name in grid.mat.ARMS:
                    a = r["arms"][name]
                    a.update(rank=rank, gradient_hash=hashed(g/8), activation_hash=hashed(x),
                        prefix_hash=draw, mask_hash=mask, original_hash=digest("original"),
                        unique_counts=[2,1,1], error_norm=1., delta_s=a["cost"]-a["costs"][0],
                        cross=-1. if name=="E" else 0., metric_hash=digest("metric"),
                        bank_hash=digest(a["family"]), seed=int(np.random.SeedSequence(
                            [seed,0,0,0,0]).generate_state(1, dtype=np.uint64)[0]))
                path = cell/"records.jsonl"
                path.write_bytes(json.dumps(r).encode()+b"\n")
                s.update(records_sha256=file_digest(path), audit_sha256=write_once(cell/"audit.json",self.audit))
            pins["summaries"][str(rank)] = write_once(cell/"summary.json", s)

    def invoke(self):
        pin = save(self.path, self.pins)
        grid.main(["--pins",str(self.path),"--pins-sha256",pin,"--runs",str(self.root),
                   "--mask",str(self.mask),"--out",str(self.out)])
        return json.loads(self.out.read_bytes())

    def test_grid(self):
        r = self.invoke()
        self.assertEqual((r["fit_cells"], r["omitted_cells"]), (6,3))
        self.assertFalse(r["quality_measured"])
        self.assertEqual(r["seeds"]["11"]["cells"]["8"]["different_units"], {"B/C":0,"D/E":1})
        self.assertNotIn("secret-", self.out.read_text())
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_mask_requires_integer_calibration(self):
        path = self.mask/"units.json"
        data = json.loads(path.read_bytes())
        for key in ("seed", "n"):
            with patch.dict(data["calibration"], {key:float(data["calibration"][key])}):
                self.pins["mask_sha256"] = save(path,data)
                with self.assertRaisesRegex(ValueError, "wrong M04 mask"):
                    self.invoke()

    def test_projected_fallback_keeps_removed_rank(self):
        fam = {k:dict(outputs_hex=[None, "x", None], removed_ranks=[8,8,0])
               for k in ("activation","predictive","random")}
        fam["direct"] = dict(outputs_hex=["x","x",None], removed_ranks=[0,0,0])
        grid.check_removed(fam, 8)
        fam["predictive"]["removed_ranks"] = [0,8,0]
        with self.assertRaises(ValueError):
            grid.check_removed(fam, 8)

    def test_cost_metadata_never_leaks(self):
        pins = self.pins["seeds"]["11"]
        path = self.root/"m05-pilot-11-64-21"/pins["cost"]
        pins["cost_sha256"] = save(path,dict(json.loads(path.read_bytes()),document_id="secret-x"))
        with self.assertRaises(ValueError):
            self.invoke()

    def test_prior_pin_cost_and_shards(self):
        pins = self.pins["seeds"]["11"]
        root = self.root/"m05-pilot-11-64-21"
        for k in ("index_016","index_064","cost_sha256"):
            with patch.dict(pins,{k:"f"*64}), self.assertRaises(ValueError):
                self.invoke()
        for j in (0,7):
            part = root/f"fit-{j:03}.npz"
            original = part.read_bytes()
            part.write_bytes(original+b"x")
            with self.assertRaises(ValueError):
                self.invoke()
            part.write_bytes(original)
        path = root/pins["cost"]
        pins["cost_sha256"] = save(path,dict(json.loads(path.read_bytes()),cached_shards=3))
        with self.assertRaises(ValueError):
            self.invoke()

    def test_false_omission_or_missing_cell(self):
        pins = self.pins["seeds"]["11"]["summaries"]
        with patch.dict(pins,{"4":"a"*64}), self.assertRaises(ValueError):
            self.invoke()
        path = self.root/"m05-cell-11-64-32-21"/"summary.json"
        pins["32"] = save(path,dict(json.loads(path.read_bytes()),deficient_units=[]))
        with self.assertRaises(ValueError):
            self.invoke()

    def test_bad_omitted_view_even_if_all_omitted(self):
        path = self.root/"m05-cell-11-64-32-21"
        s = json.loads((path/"summary.json").read_bytes())
        s["view_sha256"] = digest("wrong")
        pin = save(path/"summary.json", s)
        p = dict(s["pins"])
        del p["rank"]
        with self.assertRaises(ValueError):
            grid.cell(path,pin,32,p,s["index_sha256"],s["numerical_ranks"],
                      s["block_ranks"],self.mask,None,None)

    def test_equal_document_and_position_require_equal_prefix(self):
        x = dict(document_id="same", position=220, prefix_sha256=digest("prefix"), label=10)
        seen = {}
        grid.check_prefix(seen,x)
        grid.check_prefix(seen,dict(x,label=1))
        with self.assertRaises(ValueError):
            grid.check_prefix(seen,dict(x,prefix_sha256=digest("other")))

    def test_repin_cannot_forge_winner_or_gradient(self):
        root = self.root/"m05-cell-11-64-8-21"
        summary = json.loads((root/"summary.json").read_bytes())
        base = json.loads((root/"records.jsonl").read_bytes())
        for field,value in (("costs",[0.]*64),("gradient_hash",digest(99)),("bank_hash",digest(30))):
            r = deepcopy(base)
            r["arms"]["E"][field] = value
            summary["records_sha256"] = save(root/"records.jsonl",r)
            self.pins["seeds"]["11"]["summaries"]["8"] = save(root/"summary.json",summary)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.invoke()
