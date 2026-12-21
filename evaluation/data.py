"""Private V01 split construction. Only the independent custodian handles sources.

The source adapter is responsible for canonical origin IDs, rights clearance,
tokenizing entire UTF-8 documents with the declared revision and attesting
coverage of the local exclusions. Hashes bind those claims, not their truth.
"""
from array import array
from collections import Counter
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import re
import unicodedata

from .manifest import digest, write_once

DOMAINS = ("prose_en", "math_en", "code", "prose_es")
CATEGORIES = {"parent", "calibration", "windows", "readme", "pilot", "capability", "mmlu256"}
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
RULE = "v01-sha256-origin-round-robin-256"
FIELDS = "id origin domain source version family language license use_rights redistribution text".split()


def _normalized(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing string field")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _check_history(rows, evidence):
    if set(evidence) != CATEGORIES or any(
            not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
            for v in evidence.values()):
        raise ValueError("missing history evidence")
    if {r.get("category") for r in rows} != CATEGORIES:
        raise ValueError("history coverage")
    old = [_normalized(r.get("question")) for r in rows if r["category"] == "mmlu256"]
    if len(set(old)) != 256 or len(old) != 256:
        raise ValueError("expected 256 old questions")
    if sum(len(r.get("tokens", [])) for r in rows if r["category"] == "calibration") < 98304:
        raise ValueError("incomplete calibration")


class _Overlap(ValueError):
    """Only these rejections may be skipped during ordered source selection."""


def _project(origin):
    """Conservative fork proxy for GitHub URLs and owner/repo entries in CodeSearchNet."""
    repo = _normalized(origin).removeprefix("https://github.com/").rstrip("/")
    if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9_.-]+", repo):
        return None
    name = repo.split("/")[1].removesuffix(".git")
    return "".join(c for c in unicodedata.normalize("NFKD", name) if c.isalnum())


class _Index:
    """Compare candidates against history and each other, never history vs history."""

    def __init__(self):
        self.ids = set()
        self.seen = {}
        self.runs = set()
        self.postings = {}
        self.sizes = []
        self.owners = []

    def add(self, row, revision, historical=False, *, window=None):
        rid = _normalized(row.get("id"))
        if rid in self.ids:
            raise _Overlap("duplicate ID")
        keys = {}
        if row.get("tokenizer_revision", revision) != revision:
            raise ValueError("tokenizer mismatch")
        if not any(k in row for k in ("text", "question", "tokens")):
            raise ValueError("empty exclusion")
        for field in ("origin", "question", "text"):
            if field in row:
                kind = "origin" if field == "origin" else "content"
                key = (kind, _normalized(row[field]))
                if not historical and key in self.seen and self.seen[key] != rid:
                    raise _Overlap(f"duplicate {field}: {rid}")
                keys[key] = rid
        if "origin" in row and (historical or row.get("domain") == "code"):
            project = _project(row["origin"])
            if project is not None:
                key = ("project", project)
                if not historical and (not project or key in self.seen):
                    raise _Overlap("ambiguous or repeated project name")
                keys[key] = rid
        if historical and "tokens" not in row:
            self.ids.add(rid)
            self.seen.update(keys)
            return
        seq = row.get("tokens")
        if not isinstance(seq, list) or not seq or any(type(t) is not int or not 0 <= t < 151936 for t in seq):
            raise ValueError("invalid tokens")
        key = ("tokens", digest(seq))
        if not historical and key in self.seen:
            raise _Overlap(f"duplicate tokens: {rid}")
        keys[key] = rid
        # Every offset, including runs crossing a future window boundary.
        packed = array("I", seq).tobytes()
        runs = {packed[i:i+128] for i in range(0, len(packed)-124, 4)}
        if not historical and not self.runs.isdisjoint(runs):
            raise _Overlap(f"32-token overlap: {rid}")
        pending = [self._grams(rid, packed, historical)]
        if window is not None and window != seq:
            pending.append(self._grams(rid, array("I", window).tobytes()))

        # No index state is published until both full document and slice pass.
        self.ids.add(rid)
        self.seen.update(keys)
        self.runs.update(runs)
        for grams in pending:
            self._store(rid, grams)

    def check_grams(self, rid, packed):
        self._store(rid, self._grams(rid, packed))

    def _grams(self, rid, packed, historical=False):
        grams = {packed[i:i+20] for i in range(0, len(packed)-16, 4)}
        if not historical:
            intersections = Counter(j for gram in grams for j in self.postings.get(gram, ()))
            for j, shared in intersections.items():
                if self.owners[j] != rid and 5 * shared >= 4 * (len(grams) + self.sizes[j] - shared):
                    raise _Overlap(f"Jaccard >= 0.8: {rid}")
        return grams

    def _store(self, rid, grams):
        for gram in grams:
            self.postings.setdefault(gram, []).append(len(self.sizes))
        self.sizes.append(len(grams))
        self.owners.append(rid)


def _entry(row, seed, revision, task):
    tokens = row["tokens"]
    start = 0 if task else int(digest([seed, "window", row["origin"]]), 16) % (len(tokens)-255)
    selected = tokens if task else tokens[start:start+256]
    result = {k: row[k] for k in FIELDS if k != "text"}
    result.update(original_sha256=_hash(row["text"]),
                  normalized_sha256=_hash(_normalized(row["text"])),
                  document_tokens_sha256=digest(tokens), tokens_sha256=digest(selected),
                  tokenizer_revision=revision, start=start, tokens=selected,
                  sampling="full-task" if task else RULE)
    if task:
        result["question_sha256"] = _hash(_normalized(row["question"]))
    return result


def _real_tokenizer(sources):
    if sources["tokenizer_revision"] != TOKENIZER:
        raise ValueError("unrecognized tokenizer")
    import json
    catalog = Path(__file__).resolve().parents[1] / "experiments/fisher/sources.json"
    pin = json.loads(catalog.read_bytes())["history_index_sha256"]
    if digest(sources["history_evidence"]) != pin:
        raise ValueError("history pin mismatch")
    for category in CATEGORIES:
        report = sources.get("reports", {}).get(category)
        rows = [r for r in sources["history"] if r["category"] == category]
        if (not report or digest(report) != sources["history_evidence"][category]
                or report.get("rows_sha256") != digest(rows)
                or report.get("category") != category or not report.get("files")
                or report.get("count") != len(rows)
                or report.get("tokens") != sum(len(r["tokens"]) for r in rows)):
            raise ValueError("unverified history report")
    from tokenizers import Tokenizer
    data = Path("build/Qwen3-8B/tokenizer.json").read_bytes()
    if sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("tokenizer bytes changed")
    return Tokenizer.from_buffer(data)


def task_prompt(row):
    """Reconstruct the exact input from the independent source fields before indexing."""
    question = row.get("question")
    _normalized(question)
    if row["domain"] == "gsm8k":
        return question + "\nEnd your answer with a single line of the form #### integer."
    if row["domain"] != "mmlu":
        raise ValueError("invalid task")
    subject, choices = row.get("subject"), row.get("choices")
    if (not isinstance(subject, str) or not re.fullmatch("[a-z0-9_]+", subject)
            or not isinstance(choices, list) or len(choices) != 4
            or not all(isinstance(c, str) and c.strip() for c in choices)):
        raise ValueError("invalid MMLU prompt fields")
    subject = subject.replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {subject}."
    options = [f"{letter}. {choice}" for letter, choice in zip("ABCD", choices, strict=True)]
    return "\n".join([header, "", question, *options, "Answer:"])


def build_splits(sources, seed):
    if type(seed) is not int:
        raise ValueError("integer seed required")
    sources = deepcopy(sources)
    revision = sources.get("tokenizer_revision")
    _normalized(revision)
    history = sources.get("history", [])
    _check_history(history, sources.get("history_evidence", {}))
    tokenizer = None if sources.get("synthetic") is True else _real_tokenizer(sources)
    index = _Index()
    for row in history:
        index.add(row, revision, historical=True)

    groups = {domain: {} for domain in DOMAINS}
    for task, rows in ((False, sources["documents"]), (True, sources.get("tasks", []))):
        for row in rows:
            for field in FIELDS:
                _normalized(row.get(field))
            if _normalized(row["use_rights"]) == "pending_review":
                raise ValueError("preflight sources have no rights clearance")
            domain = row["domain"]
            if domain != "code" and row["language"] != ("es" if domain == "prose_es" else "en"):
                raise ValueError("language does not match domain")
            if tokenizer is not None and tokenizer.encode(row["text"], add_special_tokens=False).ids != row.get("tokens"):
                raise ValueError("document tokenizer mismatch")
            if task:
                if task_prompt(row) != row["text"]:
                    raise ValueError("prompt differs from source question or options")
            elif domain not in groups:
                raise ValueError("invalid domain")
            index.add(row, revision)
            if not task:
                if len(row["tokens"]) < 256:
                    raise ValueError("short document")
                groups[domain][row["origin"]] = row

    # Conservatively reject repeated origins above. Never split their fragments.
    ordered = []
    for group in groups.values():
        if len(group) < 448:
            raise ValueError("insufficient independent origins")
        ordered.append(sorted(group.values(), key=lambda r: digest([seed, "order", r["origin"]])))
    selected = [_entry(row, seed, revision, False) for batch in zip(*ordered) for row in batch]
    # Shorter windows can have higher Jaccard even when no 32-token run matches.
    for entry in selected:
        index.check_grams(_normalized(entry["id"]), array("I", entry["tokens"]).tobytes())
    return dict(seed=seed, synthetic=tokenizer is None, sources=sources, source_lock_sha256=digest(sources),
                fit=selected[:512], dev=selected[512:768], test=selected[768:],
                tasks=[_entry(r, seed, revision, True) for r in sources.get("tasks", [])])


def verify_splits(manifests, *, expected_sha256=None):
    """Replay from full inputs. Pin expected_sha256 externally to detect wholesale replacement."""
    try:
        actual = digest(manifests)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError("untrusted manifest")
        replay = build_splits(manifests["sources"], manifests["seed"])
        if digest(replay) != actual:
            raise ValueError("split replay mismatch")
    except (AttributeError, KeyError, TypeError) as err:
        raise ValueError("invalid split schema") from err


def _check_release(manifests, *, private=False):
    """A custodian approves the exact partition. Re-seeding can reveal holdout rows."""
    import json
    if manifests.get("synthetic") is not False:
        raise ValueError("synthetic splits cannot be released")
    lock = Path(__file__).resolve().parents[1] / "experiments/fisher/sources.json"
    catalog = json.loads(lock.read_bytes())
    if (catalog.get("status") != "approved_for_evaluation" or
            catalog.get("approved_manifest_sha256") != digest(manifests)):
        raise ValueError("missing custodian approval for this partition")
    if private and catalog.get("allow_private_export") is not True:
        raise ValueError("development approval does not permit private export")
    verify_splits(manifests)


def developer_view(manifests):
    _check_release(manifests)
    return dict(fit=deepcopy(manifests["fit"]), dev=deepcopy(manifests["dev"]),
                hashes={k: digest(manifests[k]) for k in ("fit", "dev", "test", "tasks", "sources")})


def save_private(directory, manifests):
    """Use a fresh directory under the evaluator’s private ACL. Export only developer_view."""
    _check_release(manifests, private=True)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {k: write_once(directory / f"{k}.json", manifests[k])
              for k in ("fit", "dev", "test", "tasks", "sources")}
    return write_once(directory / "index.json", dict(seed=manifests["seed"],
                      hashes=hashes, manifest_sha256=digest(manifests)))
