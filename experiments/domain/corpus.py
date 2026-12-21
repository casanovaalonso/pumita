"""Run from repository root with python -m experiments.domain.corpus."""
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

from tools.vendor.lamq.tokenizer import Tekken

MANIFEST = Path("results/domain/sources.json")
OUTPUT = Path("build/domain/corpus.json")
MODEL = Path.home() / "Documents/models/NemoChonk-Nano-95B-A7B-Preview"


def prose(text):
    text = re.sub(r"(?ms)^ *(\x60{3}|~~~).*?^ *\1.*?$|<!--.*?-->", "", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)|<[^>]+>|https?://\S+", r"\1", text)
    lines = []
    for line in text.splitlines():
        if line.startswith(("!", "[", "    ", "|", "..", "\t", "#", "$", ">")):
            continue
        line = re.sub(r"[\x60*_]", "", line).strip()
        if len(re.findall(r"[a-zA-Z]{2,}", line)) >= 5 and not re.search(
            r"(?i)license|copyright|@|www\.|\[!|\{\{|://", line
        ):
            lines.append(line)
    return " ".join(lines)


def code(text, lang):
    # Skip headers and standalone comments, including Rust API docs.
    if lang == "cpp":
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    marker = "#" if lang == "python" else "//"
    body = "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith(marker))
    pattern = {"python": r"^ *(?:async )?def ", "rust": r"^ *.*?\bfn ",
               "cpp": r"^ *[a-zA-Z_][^#\n]*\) *(?:const *)?(?:noexcept *)?\s*\{"}[lang]
    start = re.search(pattern, body, re.M)
    return body[start.start():] if start else body.lstrip()


def fetch(row):
    url = "https://raw.githubusercontent.com/{repo}/{revision}/{path}".format(**row)
    with urlopen(url, timeout=30) as f:
        data = f.read()
    digest = hashlib.sha256(data).hexdigest()
    if row["sha256"] != digest or row["url"] != url:
        raise ValueError(url)

    text = data.decode("utf-8-sig")
    return prose(text) if row["domain"] == "general" else code(text, row["lang"])


def validate(rows, tokenizer):
    assert len(rows) == len({r["id"] for r in rows}) == 36
    assert len({r["repo"] for r in rows}) == 18
    assert all(len(r["tokens"]) == 384 and min(r["tokens"]) >= tokenizer.offset for r in rows)
    assert Counter((r["lang"], r["split"], r["domain"]) for r in rows) == Counter({
        (lang, split, domain): n for lang in ("python", "cpp", "rust")
        for split, n in (("cal", 3), ("val", 1), ("test", 2))
        for domain in ("code", "general")})
    for repo in {r["repo"] for r in rows}:
        pair = [r for r in rows if r["repo"] == repo]
        assert len({(r["split"], r["lang"]) for r in pair}) == 1
        assert {r["domain"] for r in pair} == {"code", "general"}
    shingles = [set(zip(*(r["tokens"][i:] for i in range(8)))) for r in rows]
    assert all(len(a & b) / len(a | b) < 0.3 for a, b in combinations(shingles, 2))


def main():
    sources = json.loads(MANIFEST.read_bytes())
    tokenizer = Tekken(MODEL)
    rows = []
    with ThreadPoolExecutor(10) as pool:
        for src, text in zip(sources, pool.map(fetch, sources)):
            tokens = tokenizer.encode(text[:8000])[:384]
            if len(tokens) != 384:
                raise ValueError(src["id"])
            row = {key: src[key] for key in ("id", "repo", "lang", "split", "domain")}
            rows.append(dict(row, tokens=tokens))
    validate(rows, tokenizer)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rows).encode()
    if not OUTPUT.exists() or OUTPUT.read_bytes() != payload:
        OUTPUT.write_bytes(payload)
    print(f"Validated {len(rows)} documents of 384 tokens each")


if __name__ == "__main__":
    main()



