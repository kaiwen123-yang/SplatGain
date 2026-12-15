"""Pose-contrast cross-attention without an N-by-N attention matrix."""
from typing import NamedTuple

import torch
from torch import Tensor, nn


class ContrastOutput(NamedTuple):
    state: Tensor
    contrast: Tensor
    weights: Tensor
    valid: Tensor
    pose: Tensor


class PoseContrastAttention(nn.Module):
    """One query per group. Reference and candidate masks must be disjoint.

    Only residual may carry the additive J delta perturbation. Rejection leaves
    the query unchanged. The caller must check valid before consuming results.
    """

    def __init__(self, width: int, heads: int, pose_dim: int = 6, *,
                 rcond: float = 1e-4, max_l1: float = 20.0):
        super().__init__()
        if min(width, heads, pose_dim) < 1 or width % heads:
            raise ValueError("Require positive sizes and width divisible by heads")
        if not (0 < rcond < 1 and max_l1 >= 1):
            raise ValueError("Invalid conditioning or amplification threshold")
        self.width, self.heads, self.pose_dim = width, heads, pose_dim
        self.rcond, self.max_l1 = rcond, max_l1
        self.q = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.fuse = nn.Linear(width + heads, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, query: Tensor, features: Tensor, residual: Tensor,
                jacobian: Tensor, reference: Tensor, candidate: Tensor,
                precision: Tensor | None = None, *, mode: str = "signed") -> ContrastOutput:
        """Shapes: [B,C], [B,N,C], [B,N], [B,N,D], [B,N], [B,N], [B,N]."""
        if mode not in {"signed", "external", "plain", "geometry"}:
            raise ValueError("Unknown mode")
        b, n, c = features.shape
        h, d = self.heads, self.pose_dim
        if (n < 1 or c != self.width or query.shape != (b, c)
                or jacobian.shape != (b, n, d) or residual.shape != (b, n)
                or reference.shape != (b, n) or candidate.shape != (b, n)):
            raise ValueError("Inconsistent batch, token, width or pose dimensions")
        if reference.dtype != torch.bool or candidate.dtype != torch.bool:
            raise TypeError("Masks must be boolean")
        if precision is None:
            precision = torch.ones_like(residual)
        if precision.shape != (b, n):
            raise ValueError("Expected scalar precision per token")
        if (any(t.dtype != query.dtype for t in (features, residual, jacobian, precision))
                or query.dtype not in (torch.float32, torch.float64)):
            raise TypeError("Use the same float32 or float64 dtype throughout")
        good = (torch.isfinite(residual) & torch.isfinite(precision) & (precision > 0)
                & torch.isfinite(features).all(-1) & torch.isfinite(jacobian).all(-1))
        ref, cand = reference & good, candidate & good
        ok = ~(reference & candidate).any(-1) & cand.any(-1)
        if not torch.isfinite(query).all():
            raise ValueError("Query must be finite")
        safe = good & (reference | candidate)
        r = residual.masked_fill(~safe, 0)
        j = jacobian.masked_fill(~safe[..., None], 0)
        p = precision.masked_fill(~safe, 0)
        f = features.masked_fill(~safe[..., None], 0)

        # Positive attention selects candidates. Other values never see raw r.
        q = self.q(query).reshape(b, h, c // h)
        k, v = self.kv(f).reshape(b, n, 2, h, c // h).unbind(2)
        score = torch.einsum("bhc,bnhc->bhn", q, k) / (c // h) ** 0.5
        if mode == "geometry":
            score = torch.zeros_like(score)
        score = score + p.masked_fill(~cand, 1).log()[:, None]
        score = score.masked_fill(~cand[:, None], torch.finfo(score.dtype).min)
        a = torch.softmax(score, dim=-1) * cand[:, None]
        pose = r.new_zeros(b, d)
        weights = a
        if mode != "plain":
            # Factor one shared D-by-D matrix for both the pose and all heads.
            jtw = j.transpose(1, 2) * (p * ref)[:, None]
            gram = jtw @ j
            gram = (gram + gram.transpose(1, 2)) * 0.5
            eye = torch.eye(d, dtype=j.dtype, device=j.device)
            finite = torch.isfinite(gram).all(dim=(-1, -2))
            gram = torch.where(finite[:, None, None], gram, eye)
            eig = torch.linalg.eigvalsh(gram.detach())
            ok = ok & finite & (ref.sum(-1) >= d) & (eig[:, 0] > self.rcond * eig[:, -1])
            gram = torch.where(ok[:, None, None], gram, eye)
            factor = torch.linalg.cholesky(gram)
            rhs = torch.cat([jtw @ r[..., None], (a @ j).transpose(1, 2)], dim=-1)
            sol = torch.cholesky_solve(rhs, factor)
            pose = sol[..., 0]
            weights = a - sol[..., 1:].transpose(1, 2) @ jtw
            ok = ok & (weights.abs().sum(-1) <= self.max_l1).all(-1)
        if mode == "external":
            corrected = r - (j @ pose[..., None]).squeeze(-1)
            contrast = (a @ corrected[..., None]).squeeze(-1)
        else:
            contrast = (weights @ r[..., None]).squeeze(-1)
        context = torch.einsum("bhn,bnhc->bhc", a, v).reshape(b, c)
        hidden = query + self.fuse(torch.cat([context, contrast], dim=-1))
        state = hidden + self.ff(hidden)
        ok = ok & torch.isfinite(state).all(-1) & torch.isfinite(pose).all(-1)
        return ContrastOutput(torch.where(ok[:, None], state, query),
                              contrast.masked_fill(~ok[:, None], 0),
                              weights.masked_fill(~ok[:, None, None], 0), ok,
                              pose.masked_fill(~ok[:, None], 0))
