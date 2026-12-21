"""One fixed-code scale sweep for H64 Q2."""

import torch


@torch.no_grad()
def refine_scales(w, x, q, s):
    """Return updated float32 Q2 weights and scales without changing the inputs.

    The shapes are (rows, width) for w and q, (samples, width) for x, and
    (rows, width // 64, 1) for s. Pass the original or already weighted x.
    Each group sees the accepted updates from earlier groups in the sweep.
    """
    q_new = q.clone()
    s_new = s.clone()
    if not x.numel():
        return q_new, s_new

    # Accumulate in double precision for the FP16 rounding and gain tests.
    x = x.double()
    ridge = 0.1 * x.square().sum() / x.size(1)
    error = w.double() - q
    projected_error = error @ x.T

    for group in range(s.size(1)):
        columns = slice(64 * group, 64 * (group + 1))
        old_scale = s[:, group]
        old_weights = q[:, columns]
        # Recover the same fixed levels as the H64 packer.
        levels = (((old_weights / old_scale + 3) * 0.5).round() * 2 - 3).double()
        projected_levels = levels @ x[:, columns].T

        curvature = (projected_levels.square().sum(1, keepdim=True)
                     + ridge * levels.square().sum(1, keepdim=True))
        # Earlier scale updates affect the projected residual across groups.
        # The unprojected residual of this group still has its initial value.
        slope = ((projected_error * projected_levels).sum(1, keepdim=True)
                 + ridge * (error[:, columns] * levels).sum(1, keepdim=True))

        # The positive half-precision grid starts at the smallest subnormal.
        candidate = (old_scale + slope / curvature).clamp_min(2**-24).half().double()
        delta = candidate - old_scale
        gain = delta * (2 * slope - delta * curvature)
        accept = (curvature > 0) & candidate.isfinite() & (gain > 0)
        s_new[:, group] = torch.where(accept, candidate, old_scale)
        q_new[:, columns] = torch.where(accept, levels * candidate, old_weights)
        projected_error -= torch.where(accept, delta, 0) * projected_levels

    return q_new, s_new
