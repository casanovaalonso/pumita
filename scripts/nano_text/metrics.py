"""Token-weighted paired metrics for next-token prediction and raw letter scoring."""

import math

import torch
import torch.nn.functional as F


def token_scores(a, b, targets):
    """Return one value per valid position. KL is source || candidate, in nats."""
    a, b = a.float(), b.float()
    if a.ndim != 2 or b.shape != a.shape or targets.shape != (len(a),):
        raise ValueError("Logits and targets must refer to the same positions")
    logp, logq = F.log_softmax(a, dim=1), F.log_softmax(b, dim=1)
    left, right = a.argmax(1), b.argmax(1)
    return dict(
        source_nll=F.nll_loss(logp, targets, reduction="none"),
        h64_nll=F.nll_loss(logq, targets, reduction="none"),
        kl=(logp.exp() * (logp - logq)).sum(1),
        cosine=F.cosine_similarity(a, b),
        centered_cosine=F.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)),
        top1_agreement=(left == right).float(),
        source_accuracy=(left == targets).float(),
        h64_accuracy=(right == targets).float(),
    )


def summarize(rows):
    tokens = sum(row["tokens"] for row in rows)
    means = {k: math.fsum(r["sums"][k] for r in rows) / tokens for k in rows[0]["sums"]}
    return dict(
        documents=len(rows),
        tokens=tokens,
        source_ppl=math.exp(means["source_nll"]),
        h64_ppl=math.exp(means["h64_nll"]),
        **means,
    )


def letters(rows):
    both = lost = gained = neither = 0
    for row in rows:
        a, b = row["source"] == row["gold"], row["h64"] == row["gold"]
        both += a and b
        lost += a and not b
        gained += b and not a
        neither += not a and not b
    return dict(
        n=len(rows),
        source_correct=both + lost,
        h64_correct=both + gained,
        both=both,
        lost=lost,
        gained=gained,
        neither=neither,
    )


def score_pair(hidden_a, hidden_b, head, documents, questions, options):
    offset = 0
    targets = []
    for doc in documents:
        targets.extend(doc["ids"][1:])
    if len(hidden_a) != len(targets) + len(questions) or hidden_a.shape != hidden_b.shape:
        raise ValueError("Missing or repeated output positions")
    gold = torch.tensor(targets, device=head.device, dtype=torch.long)
    pieces = []
    for pos in range(0, len(gold), 64):
        end = min(pos + 64, len(gold))

        def logits(h):
            return F.linear(h[pos:end].to(head.device), head)

        pieces.append(token_scores(logits(hidden_a), logits(hidden_b), gold[pos:end]))
    scores = {k: torch.cat([part[k] for part in pieces]).cpu().double() for k in pieces[0]}
    if not all(torch.isfinite(v).all() for v in scores.values()) or scores["kl"].min().item() < -1e-4:
        raise ValueError("Invalid next-token scores")
    text = []
    for d in documents:
        n = len(d["ids"]) - 1
        sums = {k: v[offset : offset + n].sum().item() for k, v in scores.items()}
        text.append(dict(id=d["id"], domain=d["domain"], split=d["split"], tokens=n, sums=sums))
        offset += n
    summary = {}
    for split in sorted({d["split"] for d in text}):
        rows = [d for d in text if d["split"] == split]
        summary[split] = dict(
            overall=summarize(rows),
            domains={
                domain: summarize([d for d in rows if d["domain"] == domain])
                for domain in sorted({d["domain"] for d in rows})
            },
        )

    # Score the four original letter logits at the last prompt position.
    # No extra target token is appended to any prompt.
    def choice_scores(h):
        result = []
        for x in h[offset:].split(64):
            y = F.linear(x.to(head.device), head)[:, options].float()
            result.append(y.cpu())
        return torch.cat(result)

    a, b = choice_scores(hidden_a), choice_scores(hidden_b)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite letter score")
    tasks = []
    for q, x, y in zip(questions, a, b, strict=True):
        tasks.append(
            dict(
                id=q["id"],
                task=q["task"],
                gold=q["answer"],
                source=int(x.argmax()),
                h64=int(y.argmax()),
                source_logits=x.tolist(),
                h64_logits=y.tolist(),
            )
        )
    panels = {
        task: letters([t for t in tasks if t["task"] == task]) for task in sorted({t["task"] for t in tasks})
    }
    return dict(text=summary, choice=panels), dict(documents=text, choices=tasks)
