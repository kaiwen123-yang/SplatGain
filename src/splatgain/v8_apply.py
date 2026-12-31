"""One response per physical Gaussian, even when multiple bundles nominate the same centre."""
import torch
from splatgain.v8_schur import fixed


def confidence(x):
    """Analytic control using the same writing-side counts."""
    a = torch.stack([x[..., 10:12], x[..., 30:32]], -2)
    yes, no = torch.sinh(2.*a).unbind(-1)
    return (yes+.18) / (yes + no + .36)


def infer(batch, model=None, variant="live", chunk=128):
    rows = []
    for first in range(0, len(batch["x"]), chunk):
        sel = slice(first, first+chunk)
        x, r, j, b = (batch[k][sel] for k in ("x", "r", "j", "b"))
        if model is None:
            q = confidence(x)
            sol = fixed(r, j, b, q)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                sol, logits = model(x, r, j, b, variant=variant)
            q = logits.sigmoid()
        camera = (j*sol.twist[:, None]).sum(-1)
        rows.append(torch.stack([sol.old, sol.new, q[..., 0], q[..., 1],
                                 camera, r-b-camera, sol.leverage], -1))
    return torch.cat(rows)


def aggregate(index, values, length):
    i = index.flatten()
    x = values.flatten(0, 1)
    total = x.new_zeros((length, x.shape[-1])).index_add_(0, i, x)
    cnt = torch.bincount(i, minlength=length)
    return total / cnt[:, None].clamp_min(1), cnt


def apply(pair, packet, response, *, swap=False, strength=1.):
    """Bounded write in world coordinates. No correction is made to evaluation cameras."""
    old, candidate, good_a, good_b, camera, leftover, _ = response.unbind(-1)
    choice = candidate.clamp(0., 1.)
    xyz = packet["direction"]
    first = .06 * old.clamp(-.6, .6) * good_a * (1. - .5*choice)
    second = .025 * leftover.clamp(-1., 1.) * good_b * choice
    # Strengthen only a supported surface. Adverse evidence can reduce opacity;
    # neither surface is cleared solely because another view is in front.
    pressure = .18 * (choice - .5)
    opacity_a = (.12 * (good_a-.70) - pressure - .12*(.5-good_a).relu())
    opacity_b = (.16 * (good_b-.70) + pressure - .16*(.5-good_b).relu())
    maps, counts = [], []
    for k, (g, length, opacity, q) in enumerate(zip(pair, (first, second),
                                                    (opacity_a, opacity_b), (good_a, good_b), strict=True)):
        changes = torch.cat([length[..., None]*xyz, opacity[..., None],
                             (.10*(q-.7))[..., None]], -1)
        if swap:
            changes = changes.roll(1, 1)
        delta, count = aggregate(packet["ids"][..., k], changes, len(g))
        delta = delta * strength
        h = g.clone()
        h[:, :3] += delta[:, :3]
        h[:, 10] = (g[:, 10]+delta[:, 3]).clamp(0., 1.)
        h[:, 7:9] *= torch.exp(delta[:, 4:5])
        maps.append(h)
        counts.append(count)
    return maps, counts
