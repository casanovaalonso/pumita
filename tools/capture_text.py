"""Offline capture for the direct-transfer replay. Run from the repository root."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from real_prefix import capture

MODEL = Path.home() / "Documents/models/NemoChonk-Nano-95B-A7B-Preview"
LAMQ = Path(os.environ["TEMP"]) / "lamq-audit"
OUT = Path("build/real")
SOURCES = ["src/cache.cpp", "src/vk_context.cpp", "tools/reference.py", "tools/audit_codec.py",
           "docs/Cuantizacion_espacio_nulo.md", "docs/Correcciones_T1.md",
           "docs/Informe_T2.md", "docs/Informe_T4.md"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sys.path.insert(0, str(LAMQ))
    git = ["git", "-C", str(LAMQ)]
    rev = subprocess.check_output(git+["rev-parse","HEAD"], text=True).strip()
    if rev != "2de6663dd2d704337b6eecae820d210734825814" or subprocess.check_output(
            git+["status","--porcelain","--","runtime_cuda","runtime_mlx"]):
        raise ValueError("Unexpected decoder revision or modified runtime")
    from runtime_mlx.mistral5.tokenizer import Tekken
    tok = Tekken(MODEL)
    info = {"runtime": rev, "torch":str(torch.__version__), "checkpoint": MODEL.name,
            "tokenizer_sha256":sha(MODEL/"tekken.json"), "docs":[]}
    revisions = {p.read_text().splitlines()[0] for p in (MODEL/".cache/huggingface/download").glob("*.metadata")}
    if revisions != {"8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"}:
        raise ValueError("Unexpected local checkpoint metadata")
    info["revision"] = revisions.pop()
    docs = []
    for path in SOURCES:
        text = Path(path).read_text(encoding="utf-8-sig")
        ids = tok.encode(text)[:384]
        # Never split a UTF-8 character or depend on a merge across the cut.
        while ids:
            raw = b"".join(tok.vocab[i-tok.offset] for i in ids)
            prefix = raw.decode("utf8",errors="ignore")
            if tok.encode(prefix) == ids and text.startswith(prefix):
                break
            ids.pop()
        if len(ids)<300:
            raise ValueError(path)
        docs.append(prefix)
        info["docs"].append(dict(source=path,group="code" if path.endswith((".py",".cpp")) else "docs",
            text_sha256=hashlib.sha256(prefix.encode()).hexdigest(), tokens=len(ids)+1))
        print(path,len(ids),flush=True)
    capture(MODEL,LAMQ,docs,OUT)
    for i,doc in enumerate(info["docs"]):
        doc["files"] = {p.name:sha(p) for p in (OUT/str(i)).iterdir() if p.suffix in (".i32",".f32")}
    (OUT/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
