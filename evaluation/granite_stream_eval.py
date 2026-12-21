"""Streaming Granite teacher-to-candidate KL on aligned development windows."""
import numpy as np
import torch

ARMS = ("base", "independent", "joint", "random", "shuffled")


@torch.inference_mode()
def score(model, weights, batches, n_docs):
    """Return position-weighted KL means per document and arm in local order.

    Each batch contains ids and valid arrays of shape [B,128], and document
    indices of shape [B]. At most 64 windows are held at once. The original
    layer-zero output parameter is restored on every exit.
    """
    if type(n_docs) is not int or n_docs < 1 or set(weights) != set(ARMS):
        raise ValueError("invalid document count or arms")
    layer = model.model.layers[0].block_sparse_moe.output_linear
    original = layer.weight
    for w in weights.values():
        if (not isinstance(w, torch.Tensor) or w.shape != original.shape
                or w.device != original.device or w.dtype != original.dtype):
            raise ValueError("invalid output weight")
    sums = np.zeros((len(ARMS), n_docs), dtype=np.float64)
    counts = np.zeros(n_docs, dtype=np.int64)
    try:
        for ids, valid, docs in batches:
            ids, valid, docs = np.asarray(ids), np.asarray(valid), np.asarray(docs)
            if (ids.dtype != np.int64 or ids.ndim != 2 or ids.shape[1] != 128
                    or not 1 <= ids.shape[0] <= 64 or valid.dtype != np.bool_
                    or valid.shape != ids.shape or docs.dtype != np.int64
                    or docs.shape != (len(ids),) or (docs < 0).any()
                    or (docs >= n_docs).any() or (ids < 0).any()):
                raise ValueError("invalid batch")
            positions = np.flatnonzero(valid.reshape(-1))
            doc_positions = np.repeat(docs, 128)[positions]
            np.add.at(counts, doc_positions, 1)
            tokens = torch.as_tensor(ids, device=original.device)
            layer.weight = original
            teacher = model(tokens, use_cache=False).logits
            if teacher.ndim != 3 or tuple(teacher.shape[:2]) != ids.shape:
                raise ValueError("invalid teacher logits shape")
            vocab = teacher.shape[-1]
            teacher = teacher.reshape(-1, vocab)
            for arm_index, arm in enumerate(ARMS):
                layer.weight = torch.nn.Parameter(weights[arm], requires_grad=False)
                candidate = model(tokens, use_cache=False).logits
                if tuple(candidate.shape) != (*ids.shape, vocab):
                    raise ValueError("invalid candidate logits shape")
                candidate = candidate.reshape(-1, vocab)
                # Bound FP32 temporary allocations independently of vocabulary.
                parts = []
                for start in range(0, len(positions), 512):
                    pos = positions[start:start+512]
                    index = torch.as_tensor(pos, device=original.device)
                    lp = teacher[index].float().log_softmax(-1)
                    lq = candidate[index].float().log_softmax(-1)
                    kl = (lp.exp() * (lp - lq)).sum(-1)
                    parts.append(kl)
                kl = torch.cat(parts).double().cpu().numpy()
                if not np.isfinite(kl).all() or (kl < -1e-5).any():
                    raise ValueError("invalid KL")
                np.add.at(sums[arm_index], doc_positions, np.maximum(kl, 0))
                del candidate
            del teacher
        if (counts == 0).any():
            raise ValueError("missing document positions")
        return {arm: (sums[i] / counts).tolist() for i, arm in enumerate(ARMS)}
    finally:
        layer.weight = original
