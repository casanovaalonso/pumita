"""Prepare complete upstream Ember evaluation splits from pinned Parquet files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("build/ember-2b/benchdata")
ARC = "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"
MMLU = "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe"
MBPP = "google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
FILES = {
    "arc/ARC-Easy-test": (*ARC, "ARC-Easy/test", 2376),
    "arc/ARC-Challenge-test": (*ARC, "ARC-Challenge/test", 1172),
    "mmlu/dev": (*MMLU, "all/dev", 285),
    "mmlu/test": (*MMLU, "all/test", 14042),
    "hellaswag/validation": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation", 10042),
    "winogrande/winogrande_xl-validation": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "winogrande_xl/validation", 1267),
    "gsm8k/test": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test", 1319),
    "humaneval/openai_humaneval/test-00000-of-00001": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", "openai_humaneval/test", 164),
    "mbpp/full/prompt-00000-of-00001": (*MBPP, "full/prompt", 10),
    "mbpp/full/test-00000-of-00001": (*MBPP, "full/test", 500),
    "piqa/validation": ("ybisk/piqa", "refs%2Fconvert%2Fparquet", "plain_text/validation/0000", 1838),
}


PARQUET_SHA256 = {
    "arc/ARC-Easy-test": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "arc/ARC-Challenge-test": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "mmlu/dev": "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f",
    "mmlu/test": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    "hellaswag/validation": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    "winogrande/winogrande_xl-validation": "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
    "gsm8k/test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "humaneval/openai_humaneval/test-00000-of-00001": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    "mbpp/full/prompt-00000-of-00001": "a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431",
    "mbpp/full/test-00000-of-00001": "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
    "piqa/validation": "40e1677bba609c8801deacc171d76f3e24c083f365c95a1cbda7520c923dfea2"
}


def prepare(name):
    repo, rev, split, expected = FILES[name]
    suffix = ".parquet" if repo == "ybisk/piqa" else "-00000-of-00001.parquet"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{split}{suffix}"
    path = ROOT / (name + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    old = Path("build/mmlu-all-test.parquet")
    if name == "mmlu/test" and old.exists():
        raw = old.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != PARQUET_SHA256[name]:
        raise ValueError(f"Unexpected Parquet digest for {name}")
    rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
    if len(rows) != expected:
        raise ValueError((name, len(rows), expected))
    data = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing split differs: {name}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.rename(path)
    print(name, len(rows), sha256(raw).hexdigest(), flush=True)
    return dict(url=url, rows=len(rows), parquet=sha256(raw).hexdigest(), jsonl=sha256(data).hexdigest())


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        manifest = dict(zip(FILES, pool.map(prepare, FILES), strict=True))
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
