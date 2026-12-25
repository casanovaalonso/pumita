"""Export an offline, zero-shot, four-letter Qwen4 development pilot. No inference."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from evaluation.data import _normalized
from evaluation.manifest import file_digest, write_once
from experiments.trellis_hip import qwen_bf16_corpus as corpus


OUT = ROOT / "build/qwen4-task-data"
MMLU = "build/mmlu-all-test.parquet"
ARC = "build/arc/test.parquet"
TOKENIZER = "build/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"
PREVIOUS = "results/trellis-amd/qwen3-mmlu-256.json"
PINS = {
    MMLU: "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    ARC: "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    TOKENIZER: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    PREVIOUS: "198ddd48d0b7384e195b4829bf87ee15c2dc9478260ea3896acb7e30f92ea349",
}
SEED = "qwen4-tasks-v1"
MAX_PREFIX = 503  # Caldera context 512 less eight guard positions and one forced token.
SMOKE_SHA = "d88ce25030d5297c039f1617bf2b4984cd446373ac63861231894386a1ccbfa6"
EXPANDED_SHA = "222bb88e9102fa72383c1a5c370c132c63c890872ed453c11df5840a19639137"


@dataclass(frozen=True)
class Question:
    task: str
    source_id: str
    subject: str
    text: str
    options: list[str]
    answer: int

    @property
    def id(self):
        return f"{self.task}:{self.source_id}"

    def prompt(self):
        if (type(self.answer) is not int or not 0 <= self.answer < 4
                or not all(s.strip() for s in [self.text, *self.options])):
            raise ValueError(f"Invalid question {self.id}")
        if self.task == "mmlu":
            topic = self.subject.replace("_", " ")
            start = f"The following are multiple choice questions (with answers) about {topic}.\n\n"
        else:
            start = "Question: "
        options = [f"{c}. {s}" for c, s in zip("ABCD", self.options, strict=True)]
        return "\n".join([start + self.text, *options, "Answer:"])


def arc_question(row):
    labels = row["choices"]["label"]
    if len(labels) != 4:
        return None
    if len(set(labels)) != 4 or row["answerKey"] not in labels:
        raise ValueError(f"Bad ARC labels for {row['id']}")
    return Question("arc_challenge", row["id"], "", row["question"],
                    row["choices"]["text"], labels.index(row["answerKey"]))


def record(q, encode):
    prompt = q.prompt()
    prefix = encode(prompt)
    choices = []
    for letter in "ABCD":
        suffix = encode(" " + letter)
        if len(suffix) != 1 or encode(prompt + " " + letter) != prefix + suffix:
            raise ValueError(f"Expected a single exact continuation at {q.id}")
        choices.extend(suffix)
    if not prefix or len(set(choices)) != 4:
        raise ValueError(f"Invalid prefix or choices at {q.id}")
    return dict(id=q.id, task=q.task, tokens=prefix, choices=choices, answer=q.answer)


def spans(tokens):
    raw = struct.pack(f"<{len(tokens)}i", *tokens)
    return {raw[i:i+128] for i in range(0, len(raw)-127, 4)}


def rank(q):
    return sha256(f"{SEED}:{q.id}".encode()).digest()


def sample(pool, n, encode, seen_questions, blocked_spans, offset=0):
    """Rank without inspecting answers, then skip ineligible rows in that order."""
    selected, skipped = [], Counter()
    for q in sorted(pool, key=rank)[offset:]:
        key = _normalized(q.text)
        if key in seen_questions:
            skipped["repeated_question"] += 1
            continue
        row = record(q, encode)
        if len(row["tokens"]) > MAX_PREFIX:
            skipped["over_context"] += 1
            continue
        if not blocked_spans.isdisjoint(spans(row["tokens"])):
            skipped["shared_32gram"] += 1
            continue
        seen_questions.add(key)
        selected.append(row)
        if len(selected) == n:
            return selected, dict(skipped)
    raise ValueError(f"Too few eligible questions to select {n}")


def panel(pools, encode, seen, blocked, expanded):
    """Finish the small panel before drawing any extra prompts, preserving its exact prefix."""
    rows, coverage = [], {}
    for multiplier in ((1, 3) if expanded else (1,)):
        for group, pool in sorted(pools.items()):
            info = coverage.setdefault(group, dict(pool=len(pool), skipped_before_quota={}, selected=[]))
            offset = len(info["selected"]) + sum(info["skipped_before_quota"].values())
            n = multiplier * (64 if group == "arc_challenge" else 2)
            selected, skipped = sample(pool, n, encode, seen, blocked, offset)
            info["skipped_before_quota"] = dict(Counter(info["skipped_before_quota"]) + Counter(skipped))
            info["selected"].extend(r["id"] for r in selected)
            rows.extend(selected)
    return rows, coverage


def lock_inputs(rows, expected):
    payload = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows)
    digest = sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"Unrecognized pilot input digest {digest}")
    return payload


def prepare(expanded=False):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    for name, expected in PINS.items():
        if file_digest(ROOT / name) != expected:
            raise ValueError(f"Unexpected digest for {name}")
    tokenizer = Tokenizer.from_file(str(ROOT / TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if max(tokens) >= 248044 or tokenizer.decode(tokens) != text:
            raise ValueError("Special token or failed Qwen4 text round trip")
        return tokens

    mmlu = pq.read_table(ROOT / MMLU).to_pylist()
    arc = pq.read_table(ROOT / ARC).to_pylist()
    previous = set(json.loads((ROOT / PREVIOUS).read_bytes())["rows"])
    seen = {_normalized(mmlu[i]["question"]) for i in previous}
    pools = defaultdict(list)
    for i, row in enumerate(mmlu):
        if i not in previous:
            pools[row["subject"]].append(Question("mmlu", str(i), row["subject"],
                                                  row["question"], row["choices"], row["answer"]))
    if len(pools) != 57 or len(previous) != 256 or len({r["id"] for r in arc}) != len(arc):
        raise ValueError("Unexpected coverage or duplicate IDs")
    pools["arc_challenge"] = [q for row in arc if (q := arc_question(row)) is not None]

    # Compare against pinned Qwen4 history, including both versions of calibration.
    block = corpus.exclusions()
    for name in ("ldlq35/largefit/manifest.json", "ldlq35/largefit/strict/manifest.json",
                 "expanded-data/strict/originals.json"):
        for r in json.loads(corpus.pinned(name))["records"]:
            block.grams.update(corpus.spans(corpus.pack(r["tokens"])))
            block.keys.add(("id", _normalized(r["id"])))
    rows, coverage = panel(pools, encode, seen, block.grams, expanded)
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or any(("id", _normalized(i)) in block.keys for i in ids):
        raise ValueError("ID collision")
    payload = lock_inputs(rows[:178], SMOKE_SHA)
    if expanded:
        payload = lock_inputs(rows, EXPANDED_SHA)
    lengths = [len(r["tokens"]) for r in rows]
    if sum(lengths) * 3 > 90 * 7200:
        raise ValueError("Exceeded two-hour prompt budget")
    report = dict(
        use="Development only. Full ARC test previously scored by continuation likelihood.",
        datasets={"cais/mmlu/all/test": len(mmlu), "allenai/ai2_arc/ARC-Challenge/test": len(arc)},
        source_sha256=PINS, history_sha256=corpus.PINS, inputs_sha256=sha256(payload).hexdigest(),
        sampling=f"Ascending SHA256('{SEED}:' + id) per sorted stratum. MMLU uses zero-based row IDs. "
                 "Draw 2 per subject and 64 ARC first, then 6 and 192 more for the expanded panel.",
        smoke_prefix_sha256=SMOKE_SHA, expanded=expanded,
        exclusions=dict(qwen3_mmlu_rows=len(previous), arc_non_four=len(arc)-len(pools["arc_challenge"]),
                        repeated_normalized_questions=True, history_shared_32_token_spans=0),
        coverage=coverage, tasks=dict(Counter(r["task"] for r in rows)), count=len(rows),
        protocol="Zero-shot raw completion, no special tokens. Original option order relabeled A-D. "
                 "Score a single space-prefixed letter after Answer: (not ARC acc_norm).",
        letter_ids=rows[0]["choices"], max_prefix=MAX_PREFIX, truncated=0,
        prompt_tokens=sum(lengths), longest=max(lengths), estimated_prompt_seconds_3x_at_90=sum(lengths)/30)
    return payload, report


MMLU_456_SHA = "8a23f3098c5c60b01caa766baf75afff4d040a20a52633a7d814610f6f594ac1"


def mmlu_subset(payload):
    """Filter the locked expanded panel, preserving every question and its original order."""
    if sha256(payload).hexdigest() != EXPANDED_SHA:
        raise ValueError("Expected the frozen 712-question panel")
    raw = b"".join(line for line in payload.splitlines(keepends=True)
                   if json.loads(line)["task"] == "mmlu")
    if sha256(raw).hexdigest() != MMLU_456_SHA:
        raise ValueError("Wrong MMLU subset")
    return raw


def export(out, payload, report, verify):
    inputs, manifest = out / "inputs.jsonl", out / "manifest.json"
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        with inputs.open("xb") as f:
            f.write(payload)
        write_once(manifest, report)
    if inputs.read_bytes() != payload or json.loads(manifest.read_bytes()) != report:
        raise ValueError("Changed inputs or manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expanded", action="store_true", help="712 prompts including the first 178")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--mmlu-from", type=Path, help="Extract 456 MMLU prompts from frozen expanded inputs.jsonl")
    args = parser.parse_args()
    if args.mmlu_from:
        if not args.out or args.expanded or args.verify:
            parser.error("--mmlu-from requires --out FILE and no other panel options")
        raw = mmlu_subset(args.mmlu_from.read_bytes())
        with args.out.open("xb") as f:
            f.write(raw)
        print("456 MMLU questions", MMLU_456_SHA)
        sys.exit(0)
    payload, report = prepare(args.expanded)
    export(args.out or (OUT / "expanded" if args.expanded else OUT), payload, report, args.verify)
    print(report["tasks"], report["prompt_tokens"], "tokens, longest", report["longest"],
          report["inputs_sha256"])
