"""Evaluator-only reconstruction. Never persist or print a confirmation window here."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .corpus import preflight_candidates
from .data import DOMAINS, TOKENIZER, _real_tokenizer, build_splits, developer_view
from .development import catalog, validate_view
from .history import build_history
from .manifest import digest, file_digest, record_run, write_once
from .selection import select_documents

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261221


def reconstruct(corpus):
    history = build_history()
    docs, summary = select_documents(preflight_candidates(corpus), history["history"],
                                     SEED, _real_tokenizer(history))
    manifest = build_splits(dict(history, documents=docs, tasks=[]), SEED)
    for name, per_domain in (("fit", 128), ("dev", 64), ("test", 256)):
        rows = manifest[name]
        if [r["domain"] for r in rows] != list(DOMAINS) * per_domain:
            raise ValueError("unbalanced partition")
    # developer_view verifies the external approval and replays all sources.
    return developer_view(manifest), dict(summary, documents_sha256=digest(docs))


def release(corpus, out):
    lock = catalog()
    view, summary = reconstruct(corpus)
    if lock != catalog():
        raise ValueError("catalog changed during reconstruction")
    if digest(summary) != lock.get("selection_sha256"):
        raise ValueError("unexpected selection summary")
    validate_view(view, lock)
    protocol = ROOT / "docs/validacion-amd/protocolo-v0.json"
    models = json.loads(protocol.read_bytes())["local_reference"]
    recipes = {name: file_digest(ROOT / name) for name in (
        "evaluation/custodian.py", "evaluation/corpus.py", "evaluation/data.py",
        "evaluation/development.py", "evaluation/history.py", "evaluation/manifest.py",
        "evaluation/selection.py", "experiments/fisher/corpus.json", "experiments/fisher/sources.json")}
    runtime = record_run(
        out, inputs=dict(tokenizer=TOKENIZER, sources=view["hashes"]["sources"],
                         manifest=lock["approved_manifest_sha256"]),
        parents=dict(protocol=file_digest(protocol),
                     historical_replay=file_digest(ROOT / "docs/validacion-amd/reproduccion-p01.json")),
        compilers=dict(python=platform.python_version(), compiler=platform.python_compiler(),
                       **{name: version(name) for name in ("numpy", "pyarrow", "tokenizers")}),
        models=dict(reference_only_bf16=models["bf16_sha256"], reference_only_a0=models["control_sha256"]),
        gpu="unused (CPU selection)", driver="not applicable", recipes=recipes,
        commands=["python -B -m evaluation.custodian --corpus <pinned-shards> --out <new-directory>"],
        seeds=[SEED])
    view_hash = write_once(out / "view.json", view)
    return write_once(out / "summary.json", dict(summary, runtime_sha256=runtime,
                                                 view_sha256=view_hash, hashes=view["hashes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(release(args.corpus, args.out))
