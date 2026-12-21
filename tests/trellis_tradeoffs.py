"""CPU probes on saved Nano traces. Never changes the bank or starts quantization."""
from collections import Counter, OrderedDict
import json

import numpy as np
from check_ldlq_gguf import ROOT, open_bank, reference


def misses(routes, priority, capacity=64):
    cache = OrderedDict()
    count = 0
    for row in routes:
        active = set(row)
        for key in row:
            if key in cache:
                cache.move_to_end(key)
        for key in row:
            if key in cache:
                continue
            if len(cache) == capacity:
                # First non-active LRU member outside the frequent set.
                victim = next(k for k in cache if k not in active and k not in priority)
                del cache[victim]
            cache[key] = None
            count += 1
    return count


def report(layer):
    trace = sorted((ROOT/'build/scale/traces').glob(f'*/{layer}.npz'))[0]
    with np.load(trace) as z:
        ids = z['ids']
        inputs = z['z'][0, 0]
    train, test = np.array_split(ids, 2)
    hot = [i for i, _ in Counter(train.ravel()).most_common(32)]
    result = dict(trace=trace.parent.name, shape=ids.shape, misses={}, fill={})
    for n in (0, 8, 16, 32):
        result['misses'][n] = sum(misses(rows, set(hot[:n])) for rows in test)
    for n in (1, 4, 32, 128, 384):
        # An expert can share weights across tokens routed to it in this batch.
        batches = test.reshape(-1, n * test.shape[-1])
        slots = sum(int(((np.bincount(row) + 15) // 16).sum()) * 16 for row in batches)
        result['fill'][n] = test.size / slots
    folder = ROOT/f'results/runs/ldlq4096-x4-v1/layer{layer}'
    table = np.fromfile(folder/'tables.bin', '<f4')
    bank = open_bank(folder)

    def evaluate(levels):
        outputs = []
        for expert in ids[0, 0]:
            h = reference(bank[expert, 0], inputs, levels)
            a = np.maximum(16 * np.tanh(h/16), 0)**2
            outputs.append(reference(bank[expert, 1], a, levels))
        return np.stack(outputs)

    expected = evaluate(table)
    actual = evaluate(table.astype('f2').astype('f4'))
    result['lut_fp16_relative_l2'] = float(np.linalg.norm(expected-actual)/np.linalg.norm(expected))
    return result


if __name__ == '__main__':
    print(json.dumps({layer: report(layer) for layer in (5, 7, 9, 12)}, indent=2))
