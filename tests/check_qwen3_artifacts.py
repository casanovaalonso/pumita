"""Cross-check every tensor and retain portable provenance of the chained pilot."""

from pathlib import Path
import json
import sys
import numpy as np

from qwen3_mmlu import digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.model import BUILD, ROOT, TYPE, PROJS, ffn_key, gguf

OUT = ROOT / "results/trellis-amd"
PARENT = {
    "KLpilot": "Joint",
    "SeqPilot": "KLpilot",
    "FisherPilot": "SeqPilot",
    "RandomPilot": "SeqPilot",
    "JointPilot": "FisherPilot",
}


def model(name):
    return BUILD / f"Qwen3-8B-{name}.gguf"


def audit(name, parent, run):
    a = gguf.GGUFReader(model(parent))
    b = gguf.GGUFReader(model(name))
    assert (
        a.fields["tokenizer.ggml.tokens"].contents() == b.fields["tokenizer.ggml.tokens"].contents()
    )
    allowed = {ffn_key(i, p) for i in range(36) for p in PROJS}
    metrics = run.get("metrics", run)
    if "selected" in metrics:
        allowed = set(metrics["selected"])
    elif name in ("SeqPilot", "JointPilot"):
        allowed = {ffn_key(i, p) for i in run["settings"]["layers"] for p in PROJS}
    assert len(a.tensors) == len(b.tensors) == 399
    changed = {}
    for u, v in zip(a.tensors, b.tensors, strict=True):
        assert u.name == v.name and np.array_equal(u.shape, v.shape)
        if u.tensor_type == v.tensor_type and np.array_equal(u.data.view("u1"), v.data.view("u1")):
            continue
        assert u.name in allowed, u.name
        if "selected" in metrics:
            assert u.tensor_type == TYPE.TRELLIS2 and v.tensor_type == TYPE.Q4_0
        else:
            assert u.tensor_type == v.tensor_type
        blocks = v.data.reshape(-1, 18)
        assert np.isfinite(blocks[:, :2].copy().view("<f2")).all()
        changed[u.name] = v.tensor_type.name
        if name == "KLpilot":
            np.testing.assert_array_equal(u.data.reshape(-1, 18)[:, 2:], blocks[:, 2:])
        if name == "SeqPilot":
            count = np.count_nonzero(np.any(u.data != v.data, axis=1))
            assert count == metrics[u.name]["accepted"]
        if name == "JointPilot":
            _, layer, projection, _ = u.name.split(".")
            old = u.data.reshape(len(u.data), -1, 18)[:, :, 2:]
            new = v.data.reshape(len(v.data), -1, 18)[:, :, 2:]
            count = np.count_nonzero(np.any(old != new, axis=(1, 2)))
            assert count == metrics[layer][projection[4:]]["changed_rows"]
    assert set(changed) == allowed
    if name == "FisherPilot":
        payload = sum(
            t.data.nbytes for t in b.tensors if ".ffn_" in t.name and t.tensor_type != TYPE.F32
        )
        assert payload == metrics["ffn_bytes"] <= metrics["ffn_limit"]
    return len(changed)


def main():
    ref = json.loads((OUT / "qwen3-joint-quality.json").read_text())
    manifest = {}
    for key in ("BF16", "Joint", *PARENT):
        path = model(key)
        info = dict(sha256=digest(path), bytes=path.stat().st_size)
        if key == "Joint":
            assert info["sha256"] == ref["models"]["Joint"]["sha256"]
        if key == "BF16":
            base = json.loads((OUT / "qwen3-mmlu-256.json").read_text())
            assert info["sha256"] == base["models"]["BF16"]["gguf_sha256"]
        if key in PARENT:
            run = json.loads(path.with_suffix(".json").read_text())
            assert info["bytes"] == run["bytes"]
            if "settings" in run:
                settings = run["settings"]
                for k in ("source", "teacher", "ids", "output"):
                    settings[k] = Path(settings[k]).name
                assert settings["source"] == model(PARENT[key]).name
                assert run["ids_sha256"] == digest(BUILD / "qwen3-sum/ids.npy")
            info.update(parent=PARENT[key], changed=audit(key, PARENT[key], run), run=run)
        manifest[key] = info
        print(key, info.get("changed", "reference"), info["bytes"], flush=True)
    (OUT / "qwen3-optimize-pilot.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
