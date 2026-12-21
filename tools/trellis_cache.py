"""Bounded paired W1/W2 slots for synchronous GGML expert graphs."""
from collections import OrderedDict
import numpy as np


class ExpertSlots:
    """One cache per GGUF model. Submit a graph before reusing its slots."""

    def __init__(self, budget_bytes, record_bytes):
        if record_bytes <= 0 or budget_bytes < record_bytes:
            raise ValueError("Cache cannot fit one expert")
        self.capacity = budget_bytes // record_bytes
        self.record_bytes = record_bytes
        self.hot = OrderedDict()
        self.hits = self.misses = self.transferred = 0

    def prepare(self, block, ids, upload):
        """Upload misses and return IDs in router order. Pin the entire active set."""
        ids = np.asarray(ids)
        if ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0 or ids.max() >= 512:
            raise ValueError("Invalid expert IDs")
        keys = [(block, int(i)) for i in ids.ravel()]
        active = dict.fromkeys(keys)
        if len(active) > self.capacity:
            raise ValueError("Split the token batch before it exceeds the cache")
        before = self.misses
        for key in active:
            if key in self.hot:
                self.hot.move_to_end(key)
        for key in active:
            if key in self.hot:
                continue
            if len(self.hot) == self.capacity:
                victim, slot = self.hot.popitem(last=False)
                assert victim not in active
            else:
                slot = len(self.hot)
            try:
                upload(key[0], key[1], slot)
            except Exception:
                # A failed transfer might have overwritten only one matrix.
                self.hot.clear()
                raise
            self.hot[key] = slot
            self.misses += 1
            self.transferred += self.record_bytes
        for key in keys:
            self.hot.move_to_end(key)
        self.hits += len(keys) - (self.misses - before)
        return np.array([self.hot[key] for key in keys], dtype="i4").reshape(ids.shape)
