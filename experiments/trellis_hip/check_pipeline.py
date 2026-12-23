"""Exercise slot reuse, graph lifetime and bounded scheduling."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from hip_encoder import HipEncoder
from hip_resident import layer_windows, plans, resident, workspace
from qwen3_trellis import levels


def check(dll):
    rng = np.random.default_rng(42)
    cap = workspace(128, 33, 8)
    assert not list(plans(32, 128, 33, 0))
    assert max(b for b, _, _ in plans(32, 128, 33, cap)) == 8
    available = 4*workspace(128, 33, 8) + 2*4*32*128*(128+33)
    assert list(layer_windows(3, 32, 128, 33, 8, 4, available)) == [(0,2,4), (2,1,4)]
    with np.testing.assert_raises(MemoryError):
        list(layer_windows(3, 32, 128, 33, 8, 4, 0))
    table = levels()
    for size, n, rows in [(8, 64, 1), (12, 128, 33), (64, 64, 7)]:
        counts = np.arange(size)+120
        x = rng.standard_normal((size,120,n), dtype=np.float32)
        raw = x.swapaxes(1,2) @ x
        weights = rng.standard_normal((size,rows,n), dtype=np.float32)
        weights[:, 0] = 0
        expected, factors = [], []
        with HipEncoder(dll, n, rows, table) as worker:
            for i in range(size):
                worker.prepare_moments(raw[i:i+1], counts[i:i+1])
                expected.append(worker.encode(weights[i]))
                factors.append(worker.read_lower())
        with resident(dll, raw, counts, weights, table) as bank:
            records = [dict(config=[size//2, 2, False], median_ms=1, setup_ms=1)]
            with bank.auto(records) as (chosen, run):
                assert chosen == (size//2, 2, False)
                np.testing.assert_array_equal(run(), expected)
            with patch("hip_resident.budget", return_value=workspace(n, rows, 2)):
                with bank.auto(records) as (chosen, run):
                    assert chosen == (2, 1, False)
                    np.testing.assert_array_equal(run(), expected)
            if size > 8:
                with np.testing.assert_raises(ValueError), bank.schedule(1, graph=True):
                    pass
            for streams, graph in ((2, False), (2, True), (3, False), (4, True)):
                with bank.schedule(size//4, streams, graph) as replay:
                    packed, lower = replay(True)
                    np.testing.assert_array_equal(packed, expected)
                    np.testing.assert_array_equal(lower, factors)
                    np.testing.assert_array_equal(replay(), expected)
                with np.testing.assert_raises(RuntimeError):
                    replay()
            with np.testing.assert_raises(ValueError), bank.schedule(0):
                pass
        with np.testing.assert_raises(RuntimeError), bank.schedule(1):
            pass
        with np.testing.assert_raises(MemoryError), resident(dll, raw, counts, weights, table, 1 << 60):
            pass
        raw[-1, 0, 0] = np.nan
        with resident(dll, raw, counts, weights, table) as bank:
            with bank.schedule(size//4, 2, True) as replay:
                with np.testing.assert_raises(RuntimeError):
                    replay()
        print(size, n, rows, "passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
