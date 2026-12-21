"""Private, in-memory V04 preflight. Neither output is a task_runner manifest.

The evaluator pins the plan independently BEFORE sampling and the question
artifact BEFORE opening references. No reader, downloader or exporter here.
"""
from array import array
from collections import Counter, defaultdict
from copy import deepcopy
import re

from .data import (_Index, _Overlap, _check_release, _normalized, _real_tokenizer,
                   verify_splits)
from .manifest import digest
from .task_sampling import _exclusions, _keys, sample_gsm8k, sample_mmlu
from .tasks import VOCAB_SIZE, parse_answer, render_prompt


_DOMAINS = {"mmlu": 2048, "gsm8k": 1024}
_META = {"source", "version", "split", "family", "license", "use_rights", "redistribution"}
_HASHES = {"archive_sha256", "questions_sha256", "references_sha256"}


def _plan(plan, pin):
    if (digest(plan) != pin or set(plan) != {"synthetic", "seed", "corpus_sha256",
            "history_sha256", "tokenizer_revision", "sources"}
            or type(plan["synthetic"]) is not bool or type(plan["seed"]) is not int
            or plan["sources"].keys() != _DOMAINS.keys()):
        raise ValueError("unapproved task plan")
    for domain, minimum in _DOMAINS.items():
        meta = plan["sources"][domain]
        if (set(meta) != _META | _HASHES | {"n"} or meta["split"] != "test"
                or meta["use_rights"] not in ({"testing"} if plan["synthetic"] else {"evaluation"})
                or type(meta["n"]) is not int or meta["n"] < minimum
                or any(_normalized(meta[k]) in {"pending_review", "unknown", "pending"} for k in _META)
                or any(not isinstance(meta[k], str) or not re.fullmatch("[0-9a-f]{64}", meta[k])
                       for k in _HASHES)):
            raise ValueError("invalid task provenance")
        if not plan["synthetic"]:
            expected = {"mmlu": ("cais/mmlu", "all"), "gsm8k": ("openai/gsm8k", "main")}
            if (meta["source"], meta["family"]) != expected[domain]:
                raise ValueError("unexpected source or configuration")


def _baseline(corpus, plan, synthetic_tokenizer):
    if (digest(corpus) != plan["corpus_sha256"] or corpus.get("synthetic") is not plan["synthetic"]
            or corpus.get("tasks") != []):
        raise ValueError("expected complete pinned V01 base without preselected tasks")
    src = corpus["sources"]
    if (digest(src["history_evidence"]) != plan["history_sha256"]
            or src["tokenizer_revision"] != plan["tokenizer_revision"]):
        raise ValueError("changed historical index or tokenizer")
    if plan["synthetic"]:
        if synthetic_tokenizer is None or src.get("synthetic") is not True:
            raise ValueError("synthetic encoder required")
        verify_splits(corpus, expected_sha256=plan["corpus_sha256"])
        tokenizer = synthetic_tokenizer
    else:
        if synthetic_tokenizer is not None:
            raise ValueError("test encoder forbidden")
        _check_release(corpus, private=True)
        tokenizer = _real_tokenizer(src)
    if getattr(tokenizer, "padding", None) or getattr(tokenizer, "truncation", None):
        raise ValueError("full unpadded token streams required")
    history = src["history"]
    _exclusions(history, "mmlu")
    index = _Index()
    revision = src["tokenizer_revision"]
    for row in history:
        index.add(row, revision, historical=True)
    windows = {r["id"]: r["tokens"] for split in ("fit", "dev", "test") for r in corpus[split]}
    for row in src["documents"]:
        index.add(row, revision, window=windows.get(row["id"]))
    return index, tokenizer, history


def _encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in ids):
        raise ValueError("invalid task tokens")
    return ids


def _overlap(index, text, tokens, rid):
    # A header or instruction can alter tokenization at either end of the question.
    packed = array("I", tokens).tobytes()
    if (("content", _normalized(text)) in index.seen or ("tokens", digest(tokens)) in index.seen
            or any(packed[i:i+128] in index.runs for i in range(0, len(packed)-124, 4))):
        raise _Overlap("task field overlap")
    return packed, index._grams(rid, packed)


def _groups(questions):
    """Connected components span both datasets. A contaminated alias vetoes its group."""
    edges = defaultdict(list)
    records = {}
    for domain in _DOMAINS:
        for row in questions[domain]:
            rid = row["id"]
            records[rid] = (domain, row)
            for key in _keys(row):
                edges[key].append(rid)
    for rid in records:
        if ("id", _normalized(rid)) not in edges:
            continue
        pending, members = [rid], {}
        while pending:
            current = pending.pop()
            if current in members:
                continue
            members[current] = records[current]
            for key in _keys(members[current][1]):
                pending.extend(edges.pop(key, ()))
        yield list(members.values())


def _screen(index, tokenizer, domain, row):
    rid = _normalized(row["id"])
    if rid in index.ids or ("origin", _normalized(row["origin"])) in index.seen:
        raise _Overlap("identity overlap")
    prompt = render_prompt(dict(row, domain=domain))
    tokens = _encode(tokenizer, prompt)
    _overlap(index, prompt, tokens, rid)
    pending = []
    for field in [row["question"], *row.get("choices", [])]:
        ids = _encode(tokenizer, field)
        packed, grams = _overlap(index, field, ids, rid)
        # One-letter options are common across independent problems.
        if field == row["question"] or len(ids) >= 5:
            pending.append((field, ids, packed, grams))
    return dict(row, domain=domain, text=prompt, tokens=tokens), pending


def _eligible(questions, index, tokenizer, revision):
    pools = {d: [] for d in _DOMAINS}
    encoded = {}
    for group in _groups(questions):
        try:
            screened = [_screen(index, tokenizer, d, row) for d, row in group]
        except _Overlap:
            continue
        if len({(d, row.get("subject")) for d, row in group}) != 1:
            raise ValueError("ambiguous task group")
        i = min(range(len(group)), key=lambda j: digest(group[j][1]))
        domain, source = group[i]
        item, pending = screened[i]
        index.add(item, revision)
        rid = _normalized(item["id"])
        for field, ids, packed, grams in pending:
            index.seen["content", _normalized(field)] = rid
            index.seen["tokens", digest(ids)] = rid
            index.runs.update(packed[j:j+128] for j in range(0, len(packed)-124, 4))
            index._store(rid, grams)
        pools[domain].append(source)
        encoded[item["id"]] = item["tokens"]
    return pools, encoded


def prepare_tasks(questions, corpus, plan, *, plan_sha256, synthetic_tokenizer=None):
    """Screen both complete projections against V01 before either sample is drawn."""
    _plan(plan, plan_sha256)
    if questions.keys() != _DOMAINS.keys():
        raise ValueError("missing question pool")
    questions = deepcopy(questions)
    seen = set()
    for domain, rows in questions.items():
        fields = {"id", "origin", "question"}
        if domain == "mmlu":
            fields.update(("subject", "choices"))
        if not isinstance(rows, list) or digest(rows) != plan["sources"][domain]["questions_sha256"]:
            raise ValueError("question pin mismatch")
        for row in rows:
            if set(row) != fields:
                raise ValueError("only question projections permitted")
            rid = _normalized(row["id"])
            _normalized(row["origin"])
            if rid in seen:
                raise ValueError("ambiguous task ID")
            render_prompt(dict(row, domain=domain))
            if domain == "mmlu" and len({_normalized(c) for c in row["choices"]}) != 4:
                raise ValueError("ambiguous choices")
            seen.add(rid)
    index, tokenizer, history = _baseline(corpus, plan, synthetic_tokenizer)
    pools, encoded = _eligible(questions, index, tokenizer, plan["tokenizer_revision"])

    selected, counts = [], {}
    for domain, draw in (("mmlu", sample_mmlu), ("gsm8k", sample_gsm8k)):
        source = plan["sources"][domain]
        result = draw(pools[domain], history, plan["seed"], source["n"])
        counts[domain] = len(questions[domain]) - sum(r["id"] in encoded for r in questions[domain])
        for item in result:
            selected.append(dict(item, tokens=encoded[item["id"]], tokens_sha256=digest(encoded[item["id"]])))
    # Commit to every source row, including those not drawn, without exposing excluded IDs.
    coverage = {domain: digest(sorted((r["id"], digest(r)) for r in rows))
                for domain, rows in questions.items()}
    return dict(kind="private_questions_v1", synthetic=plan["synthetic"], plan_sha256=plan_sha256,
                questions=selected, excluded=counts, coverage=coverage)


def verify_references(references, prompts, plan, *, plan_sha256, prompts_sha256):
    """Private second stage. The input projections carry a per-row canonical question digest."""
    _plan(plan, plan_sha256)
    if (digest(prompts) != prompts_sha256 or prompts.get("kind") != "private_questions_v1"
            or prompts.get("plan_sha256") != plan_sha256 or prompts.get("synthetic") is not plan["synthetic"]
            or references.keys() != _DOMAINS.keys()):
        raise ValueError("untrusted prompt or reference package")
    if (set(prompts) != {"kind", "synthetic", "plan_sha256", "questions", "excluded", "coverage"}
            or not isinstance(prompts["questions"], list)
            or prompts["coverage"].keys() != _DOMAINS.keys()
            or prompts["excluded"].keys() != _DOMAINS.keys()
            or any(type(n) is not int or n < 0 for n in prompts["excluded"].values())
            or Counter(r.get("domain") for r in prompts["questions"]) !=
            {d: plan["sources"][d]["n"] for d in _DOMAINS}):
        raise ValueError("invalid private question schema")
    lookup = {}
    for domain, rows in references.items():
        if not isinstance(rows, list) or digest(rows) != plan["sources"][domain]["references_sha256"]:
            raise ValueError("reference pin mismatch")
        for row in rows:
            if set(row) != {"id", "projection_sha256", "answer"}:
                raise ValueError("invalid reference fields")
            key = _normalized(row["id"])
            if key in lookup:
                raise ValueError("ambiguous reference ID")
            answer = row["answer"]
            if domain == "mmlu":
                if type(answer) is not int or answer not in range(4):
                    raise ValueError("invalid option index")
            elif isinstance(answer, str):
                parse_answer(answer)
            else:
                raise ValueError("invalid answer")
            lookup[key] = (domain, row)
        coverage = digest(sorted((r["id"], r["projection_sha256"]) for r in rows))
        if coverage != prompts["coverage"][domain]:
            raise ValueError("incomplete or misaligned source references")
    output = []
    for item in prompts["questions"]:
        fields = {"id", "domain", "question", "origin", "text", "tokens", "tokens_sha256"}
        if item["domain"] == "mmlu":
            fields.update(("subject", "choices"))
        if set(item) != fields or render_prompt(item) != item["text"]:
            raise ValueError("inconsistent question fields")
        tokens = item["tokens"]
        if (not isinstance(tokens, list) or not tokens or digest(tokens) != item["tokens_sha256"]
                or any(type(t) is not int or not 0 <= t < VOCAB_SIZE for t in tokens)
                or item["domain"] == "mmlu" and len({_normalized(c) for c in item["choices"]}) != 4):
            raise ValueError("invalid private prompt")
        domain, ref = lookup.pop(_normalized(item["id"]), (None, None))
        projection = {k: v for k, v in item.items() if k not in ("domain", "tokens", "text", "tokens_sha256")}
        if domain != item["domain"] or digest(projection) != ref["projection_sha256"]:
            raise ValueError("missing reference or altered question")
        output.append(dict(id=item["id"], domain=domain, answer=ref["answer"]))
    return dict(kind="private_references_v1", synthetic=plan["synthetic"], plan_sha256=plan_sha256,
                prompts_sha256=prompts_sha256, references=output)
