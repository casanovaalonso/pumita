"""Freeze local text and multiple-choice inputs. Outputs contain private token IDs."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from evaluation.data import task_prompt
from pumita.storage import atomic, canonical, digest, read

from .mistral_calibration import TEKKEN_SHA256, read_corpus


def spans(ids):
    raw = np.asarray(ids, dtype="<u4").tobytes()
    for pos in range(0, len(raw) - 127, 4):
        yield raw[pos : pos + 128]


def tasks(mmlu, arc, expanded):
    import pyarrow.parquet as pq

    pins = {
        mmlu: "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
        arc: "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
        expanded: "222bb88e9102fa72383c1a5c370c132c63c890872ed453c11df5840a19639137",
    }
    if any(digest(k) != v for k, v in pins.items()):
        raise ValueError("Unexpected task data or selection")
    questions = pq.read_table(mmlu).to_pylist()
    science = {q["id"]: q for q in pq.read_table(arc).to_pylist()}
    selected = [
        dict(id=i, task="legacy256") for i in sorted(random.Random(0).sample(range(len(questions)), 256))
    ]
    selected.extend(json.loads(row) for row in expanded.read_bytes().splitlines())
    for item in selected:
        task = item["task"]
        index = item["id"] if task == "legacy256" else item["id"].split(":", 1)[1]
        if task == "arc_challenge":
            q = science[index]
            answer = q["choices"]["label"].index(q["answerKey"])
            subject = "arc"
            options = [f"{k}. {v}" for k, v in zip("ABCD", q["choices"]["text"], strict=True)]
            text = "\n".join(["Question: " + q["question"], *options, "Answer:"])
        else:
            q = questions[int(index)]
            text = task_prompt(dict(domain="mmlu", **q))
            subject, answer = q["subject"], q["answer"]
            if task == "legacy256":
                subject = subject.replace("_", " ")
        if item.get("answer", answer) != answer:
            raise ValueError("Gold label changed")
        yield dict(task=task, id=item["id"], answer=answer, subject=subject), text


def freeze(tokenizer, fit, control, dev, mmlu, arc, expanded, out):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    if digest(tokenizer) != TEKKEN_SHA256:
        raise ValueError("Unexpected tokenizer")
    tk = Tekkenizer.from_file(tokenizer)

    def encode(text):
        ids = tk.encode(text, bos=False, eos=False)
        if tk.decode(ids) != text or not all(1000 <= k < 262144 for k in ids):
            raise ValueError("Invalid text tokenizer round trip")
        return ids

    manifest, calibration = read_corpus(fit)
    _, replay = read_corpus(control)
    if len(replay) != 32:
        raise ValueError("Expected 32 control documents")
    blocked = {b for ids in calibration for b in spans(ids)}
    records = read(dev / "originals.json")["records"]
    docs = []
    for i, rec in enumerate(records[:160]):
        raw = (dev / "docs" / f"{i:04d}.txt").read_bytes()
        if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError("Wrong document hash")
        ids = encode(raw.decode("utf8"))[:256]
        if i < 32 and replay[i].tolist() != ids:
            raise ValueError("Control window changed")
        docs.append(
            dict(
                id=i,
                domain=rec["domain"],
                sha256=rec["sha256"],
                ids=ids,
                split="control" if i < 32 else "fresh",
            )
        )
    if len(docs) != 160 or len({tuple(d["ids"]) for d in docs}) != 160:
        raise ValueError("Missing or repeated documents")
    options = [encode(" " + k) for k in "ABCD"]
    if any(len(x) != 1 for x in options):
        raise ValueError("Expected single-token options")
    questions = []
    for item, text in tasks(mmlu, arc, expanded):
        ids = encode(text)
        if any(encode(text + " " + k) != ids + v for k, v in zip("ABCD", options, strict=True)):
            raise ValueError("Unstable letter tokenization")
        questions.append(dict(**item, ids=ids, overlap32=len(blocked.intersection(spans(ids)))))
    if any(blocked.intersection(spans(d["ids"])) for d in docs + questions):
        raise ValueError("32-token span overlaps calibration")
    data = dict(
        tokenizer=TEKKEN_SHA256,
        fit=manifest["corpus_sha256"],
        dev=digest(dev / "originals.json"),
        mmlu=digest(mmlu),
        arc=digest(arc),
        expanded=digest(expanded),
        options=[k[0] for k in options],
        documents=docs,
        questions=questions,
    )
    payload = canonical(data)
    if out.exists():
        if out.read_bytes() != payload:
            raise FileExistsError(out)
    else:
        atomic(out, payload)
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "fit", "control", "dev", "mmlu", "arc", "expanded", "out"):
        parser.add_argument(name, type=Path)
    freeze(**vars(parser.parse_args()))
