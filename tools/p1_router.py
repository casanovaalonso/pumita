"""Per-expert routing coefficients for the P1 calibration experiment."""

import torch


def expert_samples(
    z: torch.Tensor, ids: torch.Tensor, g: torch.Tensor, expert: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select latent rows and their coefficients in trace order."""
    if z.ndim != 2 or z.size(1) == 0 or not z.is_floating_point():
        raise ValueError("z must be a floating-point matrix with positive width")
    if ids.shape != (len(z), 10) or g.shape != ids.shape:
        raise ValueError("ids and g must both have shape (len(z), 10)")
    if ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("ids must contain integers")
    if not g.is_floating_point():
        raise ValueError("g must contain floating-point coefficients")
    if z.device != ids.device or z.device != g.device:
        raise ValueError("z, ids and g must be on the same device")
    if type(expert) is not int or not 0 <= expert <= torch.iinfo(torch.int64).max:
        raise ValueError("expert must be a nonnegative int64 ID")
    if (ids < 0).any():
        raise ValueError("ids must be nonnegative")

    # Promote narrow IDs to prevent torch's scalar comparison from wrapping.
    row, column = torch.where(ids.to(torch.int64) == expert)
    if (row[1:] == row[:-1]).any():
        raise ValueError("a token cannot route to the same expert twice")
    weights = g[row, column]
    _validate_weights(weights)
    return z[row], weights


def _validate_weights(weights: torch.Tensor) -> None:
    if weights.ndim != 1 or not weights.is_floating_point():
        raise ValueError("weights must be a floating-point vector")
    if not torch.isfinite(weights).all():
        raise ValueError("weights must be finite")


def weight_inputs(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Scale each calibration row by g for a quadratic cost weighted by g².

    For W2, compute the original activation from unweighted inputs and the
    original W1 before passing that activation here. Supplying the resulting
    matrix to the optimizer also recomputes its ridge from the weighted rows.
    """
    if x.ndim != 2 or x.size(1) == 0 or not x.is_floating_point():
        raise ValueError("x must be a floating-point matrix with positive width")
    if weights.shape != (len(x),) or x.device != weights.device:
        raise ValueError("x needs one weight per row on the same device")
    _validate_weights(weights)
    return x * weights[:, None]


def effective_size(weights: torch.Tensor) -> float:
    """Return (Σg²)²/Σg⁴, or zero when the weights carry no mass."""
    _validate_weights(weights)
    if not weights.numel():
        return 0.0
    weights = weights.to(torch.float64)
    scale = weights.abs().amax()
    if scale == 0:
        return 0.0
    mass = (weights / scale).square()
    return (mass.sum().square() / mass.square().sum()).item()
