"""Visibility-local updates for sparse measurements, with an explicit observation counter."""
import torch


class LocalAdam:
    def __init__(self, parameters, lr=.08, beta=.9):
        self.lr = lr
        self.beta = beta
        self.parameters = list(parameters)
        self.state = [(torch.zeros_like(v), torch.zeros_like(v), torch.zeros_like(v[:, :1]))
                      for v in self.parameters]

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p, (m, v, t) in zip(self.parameters, self.state, strict=True):
            g = p.grad
            active = (g != 0.).any(1, keepdim=True)
            t.add_(active)
            g = g + (.0015 / p.numel()) * p
            m.copy_(torch.where(active, m.lerp(g, 1. - self.beta), m))
            v.copy_(torch.where(active, v.lerp(g.square(), .001), v))
            b1 = (1. - self.beta**t).clamp_min(1.e-6)
            b2 = (1. - .999**t).clamp_min(1.e-6)
            advance = (m / b1) / ((v / b2).sqrt() + 1.e-10)
            p.add_(torch.where(active, advance, 0.), alpha=-self.lr)


def adjust(view, t):
    """Bounded local left twist on write cameras. Exact SO(3) with smooth small-angle limit."""
    w = .012 * torch.tanh(t[:, :3])
    v = .03 * torch.tanh(t[:, 3:])
    x, y, z = w.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), 1).view(-1, 3, 3)
    a = w.norm(dim=-1, keepdim=True)[:, :, None] / torch.pi
    rotation = torch.eye(3, device=t.device, dtype=t.dtype) + torch.sinc(a) * skew
    rotation = rotation + .5 * torch.sinc(a / 2.).square() * (skew @ skew)
    r = rotation @ view[:, :3, :3]
    tr = rotation @ view[:, :3, 3:] + v[:, :, None]
    return torch.cat([torch.cat([r, tr], 2), view[:, 3:]], 1)
