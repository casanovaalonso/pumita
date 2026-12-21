"""V01 local evaluation inputs. License metadata is separate from split approval."""
from contextlib import ExitStack
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from .data import DOMAINS
from .manifest import digest

CATALOG_SHA256 = "b390e3336e86a828503d10731b8aef937639714f65a9bb4dee0eddcd2600fde8"
CC4 = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
SITE = "math.stackexchange.com"
PERMISSIVE = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}
CC_TERMS = dict(use_rights="local_evaluation_under_declared_cc_by_sa",
                redistribution="conditional_attribution_and_share_alike")


def _catalog():
    path = Path(__file__).resolve().parents[1] / "experiments/fisher/corpus.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if digest(catalog) != CATALOG_SHA256:
        raise ValueError("unexpected corpus lock")
    return catalog


def _require(row, fields):
    if not isinstance(row, dict) or not set(fields.split()) <= row.keys():
        raise ValueError("unexpected corpus schema")


def _strings(*values):
    return all(isinstance(v, str) and v.strip() for v in values)


def _wiki(stream, lang):
    host = f"{lang}.wikipedia.org"
    table = pq.ParquetFile(stream)
    columns = ["id", "url", "title", "text"]
    schema = table.schema_arrow
    if any(schema.get_field_index(k) < 0 or schema.field(k).type not in
           (pa.string(), pa.large_string()) for k in columns):
        raise ValueError("unexpected Wikipedia schema")
    for batch in table.iter_batches(columns=columns, batch_size=256, use_threads=False):
        for row in batch.to_pylist():
            if not _strings(*row.values()) or not re.fullmatch("[1-9][0-9]*", row["id"]):
                continue
            url = row["url"]
            if not url.startswith(f"https://{host}/wiki/") or not url.isprintable():
                continue
            parsed = urlsplit(url)
            if parsed.query or parsed.fragment or parsed.path == "/wiki/":
                continue
            # Use the CC option reported by the pinned dump, not a GFDL assumption.
            yield dict(id=f"{lang}wiki:{row['id']}", origin=url, language=lang,
                       license="CC-BY-SA-3.0", text=row["text"], **CC_TERMS)


def _math(stream):
    with gzip.GzipFile(fileobj=stream, mode="rb") as data:
        for line in data:
            row = json.loads(line)
            _require(row, "id source text metadata")
            meta = row["metadata"]
            _require(meta, "site url authors license all_licenses")
            authors = meta["authors"]
            url = f"https://{SITE}/questions/{row['id']}"
            if (_strings(row["text"], row["id"]) and re.fullmatch("[1-9][0-9]*", row["id"])
                    and row["source"] == "Stack Exchange" and meta["site"] == SITE
                    and meta["url"] == url and meta["license"] == CC4
                    and meta["all_licenses"] == [CC4]
                    and isinstance(authors, list) and authors and _strings(*authors)
                    and all(a.strip().casefold() != "unknown" for a in authors)):
                yield dict(id=f"{SITE}:{row['id']}", origin=url, language="en",
                           license="CC-BY-SA-4.0", text=row["text"], **CC_TERMS)


def _code(stream):
    for line in stream:
        row = json.loads(line)
        _require(row, "content ext lang size hexsha")
        records = []
        for metric in ("stars", "forks", "issues"):
            keys = [f"max_{metric}_repo_{key}" for key in ("name", "path", "head_hexsha", "licenses")]
            _require(row, " ".join(keys))
            records.append([row[k] for k in keys])
        repo, path, head, licenses = records[0]
        if (not records[0] == records[1] == records[2]
                or not isinstance(licenses, list) or len(licenses) != 1
                or not _strings(repo, path, head, row["content"], licenses[0])
                or licenses[0] not in PERMISSIVE or row["lang"] != "Python" or row["ext"] != "py"
                or not re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*/[A-Za-z0-9_.-]+", repo)
                or repo.split("/")[1] in {".", ".."} or not path.endswith(".py")
                or not path.isprintable() or "\\" in path or ":" in path
                or {"", ".", ".."}.intersection(path.split("/"))
                or not re.fullmatch("[0-9a-f]{40}", head) or head == "0"*40):
            continue
        data = row["content"].encode("utf-8")
        if type(row["size"]) is not int or len(data) != row["size"]:
            continue
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if blob == row["hexsha"]:
            yield dict(id=f"git:{repo.lower()}@{head}:{path}:{blob}", origin=repo.lower(),
                       language="Python", license=licenses[0], text=row["content"],
                       use_rights="local_evaluation_under_reported_repository_license",
                       redistribution="conditional_original_license_and_notices")


def _stream(root, catalog):
    readers = {"prose_en": lambda f: _wiki(f, "en"), "prose_es": lambda f: _wiki(f, "es"),
               "math_en": _math, "code": _code}
    with ExitStack() as stack:
        iterators = []
        for domain in DOMAINS:
            item = catalog[domain]
            stream = stack.enter_context((Path(root) / item["file"]).open("rb"))
            if stream.seek(0, 2) != item["bytes"]:
                raise ValueError(f"{domain} size mismatch")
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"{domain} digest mismatch")
            stream.seek(0)
            reader = readers[domain](stream)
            stack.callback(reader.close)
            iterators.append(reader)
        for group in zip_longest(*iterators):
            for domain, row in zip(DOMAINS, group):
                if row is not None:
                    item = catalog[domain]
                    yield dict(row, domain=domain, family=item["dataset"], version=item["revision"],
                               source=f"https://huggingface.co/datasets/{item['dataset']}/resolve/"
                                      f"{item['revision']}/{item['path']}")


def preflight_candidates(root):
    """Emit candidates in source order. The custodian still controls the partition."""
    yield from _stream(root, _catalog())
