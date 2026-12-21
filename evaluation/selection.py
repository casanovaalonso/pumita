"""Custodian-only streaming selection. The caller verifies the historical lock first."""
from .data import DOMAINS, FIELDS, TOKENIZER, _Index, _Overlap, _entry


def select_documents(candidates, history, seed, tokenizer):
    """Take the first independent rows in source order. Return private rows and public counts."""
    if type(seed) is not int or not isinstance(history, list) or not history:
        raise ValueError("integer seed and nonempty verified history required")
    if getattr(tokenizer, "truncation", None) or getattr(tokenizer, "padding", None):
        raise ValueError("tokenizer must preserve full documents")
    index = _Index()
    for row in history:
        index.add(row, TOKENIZER, historical=True)

    selected = dict.fromkeys(DOMAINS, 0)
    rejected = dict(length=0, overlap=0, quota=0)
    documents = []
    for scanned, row in enumerate(candidates, 1):
        if (not isinstance(row, dict) or row.keys() != set(FIELDS)
                or not all(isinstance(v, str) and v.strip() for v in row.values())):
            raise ValueError("invalid candidate schema")
        domain = row["domain"]
        if domain not in selected or (domain != "code" and
                                      row["language"] != ("es" if domain == "prose_es" else "en")):
            raise ValueError("invalid domain or language in candidate schema")
        if selected[domain] == 448:
            rejected["quota"] += 1
            continue
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if not isinstance(tokens, list) or any(type(t) is not int or not 0 <= t < 151936 for t in tokens):
            raise ValueError("invalid tokens")
        if not 256 <= len(tokens) <= 2048:
            rejected["length"] += 1
            continue
        document = dict(row, tokens=tokens)
        window = _entry(document, seed, TOKENIZER, False)["tokens"]
        try:
            index.add(document, TOKENIZER, window=window)
        except _Overlap:
            rejected["overlap"] += 1
            continue
        documents.append(document)
        selected[domain] += 1
        if len(documents) == 448 * len(DOMAINS):
            return documents, dict(selected=selected, scanned=scanned, rejected=rejected,
                                   pending_conflicts=0)
    raise ValueError(f"insufficient independent origins: {selected}")
