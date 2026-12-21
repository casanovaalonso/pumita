"""Independent NumPy controls for the P03 mixed Vulkan / ROCm dispatch."""
import numpy as np
if __package__:
    from .trellis import decode, transform
else:
    from trellis import decode, transform


def pack(scales, codes):
    packed = np.empty((len(codes), 18), 'u1')
    packed[:, :2] = np.asarray(scales, '<f2').reshape(-1, 1).view('u1')
    packed[:, 2:] = codes.reshape(-1, 16, 4) @ np.array([1, 4, 16, 64])
    return packed


def decode_kernel(packed, table):
    # Zero scales occur in these synthetic kernels. The file ABI forbids them.
    scales = packed[:, :2].copy().view('<f2').astype('f4')
    unit = packed.copy()
    unit[:, :2] = [0, 60]
    return decode(unit, table)[2] * scales


def beam_cpu(x, d, table):
    """Sort all extensions of four paths. Refit each trial before comparing."""
    x = x.astype('f8')
    n = len(x)
    rows = np.arange(n)[:, None]
    best = np.full(n, np.inf)
    result = np.empty((n, 18), 'u1')
    for multiple in (.8, 1., 1.2):
        scale = np.sqrt(np.mean(x*x, axis=1)) * multiple
        state = np.zeros((n, 4), int)
        history = np.zeros((n, 4, 64), 'u1')
        cost = np.full((n, 4), np.inf)
        cost[:, 0] = 0
        for j in range(64):
            options = (np.repeat(state, 4, axis=1)*4 + np.arange(16)%4) % 4096
            err = x[:, j, None] - scale[:, None]*table[options]
            scores = np.repeat(cost, 4, axis=1) + d[j]*err**2
            winners = scores.argsort(axis=1, kind='stable')[:, :4]
            cost = scores[rows, winners]
            state = options[rows, winners]
            history = history[rows, winners//4]
            history[:, :, j] = winners % 4
        codes = history[:, 0]
        y = decode_kernel(pack(np.ones(n), codes), table).astype('f8')
        fit = (x*y*d).sum(1) / np.maximum((y*y*d).sum(1), 1e-20)
        # Vulkan SPIR-V environment, Precision of Individual Operations.
        # packHalf2x16 uses implementation-defined rounding. Pin the
        # observed AMD pilot mode (toward zero).
        fit = np.maximum(0., fit)
        half = fit.astype('<f2')
        half = np.where(half > fit, np.nextafter(half, np.float16(0)), half)
        score = ((x-half[:, None]*y)**2*d).sum(1)
        better = score < best
        result[better] = pack(half, codes)[better]
        best = np.minimum(best, score)
    return result


def oracle(row, scale, d, table):
    """4096 distinct states, four predecessors each, free terminal state."""
    cost = np.full(4096, np.inf)
    cost[0] = 0.
    parents = (np.arange(4096)[:, None] >> 2) + 1024*np.arange(4)
    back = np.empty((64, 4096), '<u2')
    states = np.arange(4096)
    y = table.astype('f8') * float(scale)
    for j in range(64):
        prev = cost[parents]
        back[j] = parents[states, prev.argmin(1)]
        cost = cost[back[j]] + d[j]*(float(row[j])-y)**2
    state = cost.argmin()
    optimum = cost[state]
    codes = np.empty(64, 'u1')
    for j in reversed(range(64)):
        codes[j] = state % 4
        state = back[j, state]
    return optimum, codes


def optimal(x, scales, d, table):
    costs, paths = zip(*(oracle(row, s, d, table) for row, s in zip(x, scales, strict=True)))
    return np.array(costs), pack(scales, np.stack(paths))


def verify_paths(actual, x, d, table, costs, expected):
    np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
    y = decode_kernel(actual, table).astype('f8')
    loss = ((x-y)**2*d).sum(1)
    np.testing.assert_allclose(loss, costs, rtol=2e-6, atol=1e-6, equal_nan=False)
    # A near-optimal path is not a tie. Replay different paths with precisely
    # the DP accumulation order and unrounded scale * level in float64.
    changed = np.any(actual != expected, axis=1)
    if changed.any():
        exact = decode_kernel(actual[changed], table.astype('f8'))
        replay = np.cumsum((x[changed]-exact)**2*d, axis=1)[:, -1]
        np.testing.assert_array_equal(replay, costs[changed])


def weighted_gram():
    # Each pair is independent. Mean diagonal 1, damping 3. Choose cross
    # terms so feedback stays exactly 1/16 before rounding.
    a = np.tile([.5, 1.5], 32)
    b = np.tile([.75, .75, 1.25, 1.25], 16)
    cross = (a+3)/16
    gram = np.diag(np.concatenate([a, b]))
    gram[:64, 64:] = gram[64:, :64] = np.diag(cross)
    pivots = np.stack([a+3, b+3-cross/16])
    return gram.astype('f4'), (pivots/pivots.mean(1, keepdims=True)).astype('f4')


def ldlq_cpu(weights, table, diagonals=None):
    # Both fixtures have identical feedback after damping.
    left, right = np.split(transform(weights).astype('f4'), 2, axis=1)
    if diagonals is None:
        diagonals = np.ones((2, 64), 'f4')
    results = []
    for target, d in ((right, diagonals[1]), (left, diagonals[0])):
        beam = beam_cpu(target, d, table)
        costs, expected = optimal(target, beam[:, :2].copy().view('<f2').ravel(), d, table)
        results.append((target, costs, expected))
        if target is right:
            left += (right-decode_kernel(expected, table))/16
    return results[::-1]
