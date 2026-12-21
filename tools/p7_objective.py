"""Layer-7 calibration objective. All rows here come from calibration, never DEV."""
import math
import torch


def project(y, proj):
    norm, up = proj
    return (y * torch.rsqrt(y.square().mean(1, True) + 1e-5) * norm) @ up.T


def projected_error(reference, residual, projection):
    # Chunk the projection so even a full calibration sweep fits comfortably.
    if reference.shape != residual.shape:
        raise ValueError('Mismatched mixture shapes')
    total = 0.
    for ref, delta in zip(reference.split(512), residual.split(512)):
        diff = project(ref + delta, projection) - project(ref, projection)
        total += float(diff.double().square().sum())
    return total


def pullback(y, reference, projection):
    """Gradient of half the projected SSE wrt the mixture and a curvature proxy.

    The proxy ignores the radial term of the RMSNorm Jacobian. It is only
    used to propose grid steps. Their acceptance uses the exact forward pass.
    """
    norm, up = projection
    inv = torch.rsqrt(y.square().mean(1, True) + 1e-5)
    unit = y * inv
    diff = (unit * norm) @ up.T - project(reference, projection)
    grad = (diff @ up) * norm
    grad = inv * (grad - unit * (grad * unit).mean(1, True))
    curvature = inv.square() * (up.square().sum(0) * norm.square()).mean()
    return grad, curvature


class Mixture:
    """Start each search from the same H64 outputs. Visit each expert once.

    Only the sum is mutable. For rows routed to i, remove the original H64
    contribution, score alternatives with the other routes fixed, then install
    the decoded winner. Replaying a checkpoint performs the same installation.
    """
    def __init__(self, reference, contributions, projection):
        self.reference = reference
        self.contributions = contributions
        self.projection = projection
        self.initial = contributions.sum(1)
        self.reset()

    def reset(self):
        self.current = self.initial.clone()

    def rows(self, a, b, gates):
        return Candidates(self.reference[a], self.current[a] - self.contributions[a, b],
                          gates[:, None], self.projection)


class Candidates:
    def __init__(self, ref, others, gates, projection):
        self.ref = ref
        self.others = others
        self.gates = gates
        self.projection = projection
        self.target = project(ref, projection)

    def mixture(self, output):
        return self.others + self.gates * output

    def local_residual(self, output):
        """P6 proposal model in expert coordinates, normalized to unit mean curvature."""
        grad, scale = pullback(self.mixture(output), self.ref, self.projection)
        return grad * self.gates / (scale * self.gates.square()).mean().clamp_min(1e-12)

    def score(self, output):
        diff = project(self.mixture(output), self.projection) - self.target
        value = float(diff.double().square().sum())
        if not math.isfinite(value):
            raise ValueError('Nonfinite projected calibration loss')
        return value
