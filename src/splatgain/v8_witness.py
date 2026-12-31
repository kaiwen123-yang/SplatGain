"""Ray tests on the writing stream. No query image, query pose or ID is an input."""
import torch


def camera_set(x, t, labels, count=8):
    """For each writing half, rank views by off-axis angle and sampling distance."""
    c = t[:, :3, 3]
    a = t[:, :3, 2]
    axial = x @ a.T - (a * c).sum(1)
    dist = (x.square().sum(1, keepdim=True) + c.square().sum(1) - 2 * (x @ c.T)).clamp_min(.01).sqrt()
    score = (axial / dist - .043 * dist).masked_fill(axial <= .15, -1.e6)
    return torch.cat([score.masked_fill(labels[None] != i, -1.e7).topk(count, dim=1).indices
                      for i in (0, 1)], 1)


def signed(delta, tol, valid):
    """An obstacle in front is not free space. Missing depth carries no vote."""
    agreement = valid & (delta.abs() <= tol)
    return agreement, valid & (delta > tol), valid & (delta < -tol)


def observe(x, t, k, z, rgb, labels, count=8):
    """Project into both groups. Inputs z and rgb are millimetres and byte values."""
    fx, fy, cx, cy = k
    views = camera_set(x, t, labels, count)
    h, w = z.shape[1:]
    pose = t[views]
    c = pose[..., :3, 3]
    u, v, depth = ((x[:, None, None, :] - c[:, :, None]) @ pose[..., :3, :3]).squeeze(2).unbind(-1)
    col = (fx * u / depth.clamp_min(.1) + cx).round().long()
    row = (fy * v / depth.clamp_min(.1) + cy).round().long()
    inside = (depth > .15) & (col > 0) & (col < w - 1) & (row > 0) & (row < h - 1)
    row, col = row.clamp(1, h - 2), col.clamp(1, w - 2)
    d = z[views, row, col].float() * .001
    color = rgb[views, row, col].float() / 255.
    tol = (.025 + .006 * depth.square()).clamp(.03, .16)
    valid = inside & (d >= .30) & (d <= 8.)
    delta = d - depth
    agree, free, behind = signed(delta, tol, valid)
    local = torch.stack([z[views, row + a, col + b] for a, b in ((-1, 0), (0, 1), (1, 0), (0, -1))], 2)
    span = (local.float() * .001 - d[..., None]).abs().amax(2)
    wt = (.20 + .80 / (1 + (span / tol).square())) * valid
    support = wt * torch.exp(-.5 * (delta / tol).square()) * agree
    rejection = wt * free
    vote = support.sum(1)
    neg = rejection.sum(1)
    groups = torch.stack([f.sum(1) for f in support.chunk(2, 1)], 1)
    both = groups.amin(1)
    denom = vote[:, None].clamp_min(1.e-5)
    mean = (color * support[..., None]).sum(1) / denom
    diff = (color - mean[:, None]).abs().mean(-1)
    huber = support / (1. + (diff / .12).square())
    robust = (color * huber[..., None]).sum(1) / huber.sum(1, keepdim=True).clamp_min(1.e-5)
    direction = (x[:, None] - c) / depth[..., None].clamp_min(.15)
    update = ((support * delta)[..., None] * direction).sum(1) / (1. + vote[:, None])
    # Rows correspond to the physical primitive even when several cameras selected it.
    return torch.cat([vote[:, None], neg[:, None], both[:, None], robust,
                      update, agree.sum(1, keepdim=True), free.sum(1, keepdim=True),
                      behind.sum(1, keepdim=True), valid.sum(1, keepdim=True),
                      (support * diff).sum(1, keepdim=True) / denom], dim=1)


def evidence(g, t, k, z, rgb, labels, count=8, *, max_rows=32768):
    assert g.ndim == 2 and g.shape[1] == 14 and labels.numel() == len(t) == len(z) == len(rgb)
    assert torch.bincount(labels.long(), minlength=2).min() >= count
    block = min(max_rows, max(256, 2_000_000 // len(t)))
    out = torch.cat([observe(v, t, k, z, rgb, labels, count) for v in g[:, :3].split(block)])
    assert out.shape == (len(g), 14) and torch.isfinite(out).all()
    assert torch.equal(out[:, 9:12].sum(1), out[:, 12])
    return out


def revise(g, obs, *, depth=False, tint=False, suppress=False, footprint=False):
    """Ablatable updates in 3D. Keep geometry and colour changes independently testable."""
    if len(g) != len(obs):
        raise ValueError("evidence must align with the physical primitives")
    v, neg, both = obs[:, :3].T
    h = g.clone()
    if depth:
        shift = obs[:, 6:9]
        length = shift.norm(dim=-1, keepdim=True)
        h[:, :3] += shift / length.clamp_min(.035) * .035
    if tint:
        w = (v / (1. + v)).unsqueeze(-1)
        h[:, 11:14] = torch.lerp(g[:, 11:14], obs[:, 3:6], w).clamp(0, 1)
    if suppress:
        adverse = ((neg - v) / (neg + v + 2.)).clamp(0, 1)
        h[:, 10] *= (1. - .92 * adverse)
    if footprint:
        confidence = ((v + both - neg) / (v + both + neg + 1.)).clamp(-1, 1)
        h[:, 7:9] *= (1. + .25 * confidence[:, None])
    return h
