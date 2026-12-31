"""End-to-end geometry and photometric supervision of the actual Gaussian editor."""
import torch
from torch import nn

from splatgain.v8_apply import aggregate
from splatgain.v8_schur import RaySolver
from splatgain.v8_groups import WIDTH


def grid(x, levels):
    rounded = torch.round(x*levels)/levels
    return x + (rounded-x).detach()


def quantize(pair, reference):
    """Straight-through training approximation. Evaluation decodes the actual fixed-grid file."""
    result = []
    for g, base in zip(pair, reference, strict=True):
        lo = base[:, :3].amin(0)
        span = base[:, :3].amax(0)-lo
        coord = (g[:, :3]-lo)/span.clamp_min(1.e-8)
        xyz = lo + span * grid(coord.clamp(0., 1.), 65535.)
        result.append(torch.cat([xyz, base[:, 3:7], g[:, 7:10].half().float(),
                                 grid(g[:, 10:].clamp(0., 1.), 255.)], dim=-1))
    return result


class RenderedEditor(nn.Module):
    """One set of camera-coupled actions, trained against appearance and geometry after compositing."""
    def __init__(self, kind, *, normalized=False):
        super().__init__()
        self.solver = RaySolver(kind, WIDTH, normalized=normalized)
        self.action = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 12))
        nn.init.normal_(self.action[-1].weight, std=.0006)
        nn.init.zeros_(self.action[-1].bias)

    def propose(self, packet, variant, chunk):
        entries = []
        graph = packet.get("graph")
        if graph is not None:
            # Each physical camera and Gaussian is shared across all blocks of this item.
            chunk = len(packet["x"])
        for start in range(0, len(packet["x"]), chunk):
            sel = slice(start, start+chunk)
            x, r, j, b = (packet[k][sel] for k in ("x", "r", "j", "b"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                solution, logits, hidden = self.solver(x, r, j, b, variant, return_state=True, graph=graph)
                coeff = self.action(hidden).float().tanh()
            # The predicted pose and compliant old surface enter *before* the candidate response.
            camera = (j*solution.twist[:, None]).sum(-1)
            prob = logits.sigmoid()
            u = solution.new.clamp(0., 1.)
            old = solution.old.clamp(-1., 1.)
            residual = (r-b-camera).clamp(-1., 1.)
            if variant == "independent":
                old, residual, u = r.clamp(-1., 1.), (r-b).clamp(-1., 1.), torch.full_like(u, .5)
            parts = []
            for k, (motion, choice) in enumerate(((old, 1.-u), (residual, u))):
                a = coeff[..., 6*k:6*k+6]
                focus = prob[..., k]
                direction = x[..., 7:10] if graph is not None and k == 0 else packet["direction"][sel]
                xyz = direction * (.045 * motion * (.50+.50*a[..., 0]) * focus)[..., None]
                shape = .65*a[..., 1:3]
                alpha = .36*a[..., 3:4] + .16*(choice-.5)[..., None] + .09*(focus-.7)[..., None]
                src = x[..., 41:44]
                own = x[..., 20*k:20*k+3]
                other = x[..., 20*k+13:20*k+16]
                rgb = .28*a[..., 4:5]*(src-own) + .55*a[..., 5:6]*(other-own)
                parts.append(torch.cat([xyz, shape, alpha, rgb], -1))
            entries.append(torch.stack(parts, 2))
        return torch.cat(entries)

    def forward(self, pair, packet, variant="live", chunk=144):
        changes = self.propose(packet, variant, chunk)
        if variant == "misplace":
            changes = changes.roll(1, 1)
        edited, coverage = [], []
        for layer, g in enumerate(pair):
            d, count = aggregate(packet["ids"][..., layer], changes[:, :, layer], len(g))
            if (layer == 0 and variant == "newonly") or (layer == 1 and variant == "oldonly"):
                d = d * 0.
            scales = g[:, 7:9] * torch.exp(d[:, 3:5])
            rgb = (g[:, 11:] + d[:, 6:9]).clamp(0., 1.)
            opacity = (g[:, 10:11] + d[:, 5:6]).clamp(0., 1.)
            h = torch.cat([g[:, :3]+d[:, :3], g[:, 3:7], scales, g[:, 9:10], opacity, rgb], 1)
            edited.append(h)
            coverage.append(count)
        return edited, coverage, changes
