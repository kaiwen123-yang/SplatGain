"""Two-layer RGB readouts. Inputs are rendered field attributes, never a reference image."""
import torch


def colours(old, supplement):
    _, c0, alpha0 = old
    z1, c1, alpha1 = supplement
    a, b = alpha0[..., None], alpha1[..., None]
    supported = (z1 > 0.)[..., None]
    p = c0 - .05 * (1. - a)
    q = c1 - .05 * (1. - b)
    f = q / b.clamp_min(.5)
    baseline = torch.where(supported, torch.lerp(c0, f, .35), c0)
    # A standalone point need not explain all incident light. Only normalize
    # a foreground with observed mass, and taper the limit at zero coverage.
    def cond(m, x):
        correction = torch.clamp(m / .5, max=1.)
        return x / m.clamp_min(.5) + .05 * (1. - correction)
    normal = cond(a, p)
    both = cond(a + b, p + q)
    main = torch.where(supported, f, c0)
    conditional = torch.where(supported, torch.lerp(normal, f, .35), normal)
    # Fill a fraction of old transmittance, without attenuating the original
    # foreground. A zero-opacity supplement is exactly the original rendering.
    over = p + (1. - a) * c1
    yield "mix", baseline
    yield "old", c0
    yield "new", main
    yield "conditional", conditional
    yield "union", both
    yield "over", over
    yield "missing", torch.where(supported & (a < .5), f, baseline)
    yield "mass", torch.where(supported, torch.lerp(f, c0, .65 * a), c0)
