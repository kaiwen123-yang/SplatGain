"""Audit the near-plane off-axis projection on frozen maps. No changed defaults."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np


def bounded_field(field, K, T, size):
    """Render-only linear reparameterization, never a new Gaussian state.

    For camera-space x/z outside an extended frustum, use the projection
    Jacobian at a bounded ratio, while retaining the true projected centre.
    Right multiply J by a rank-one shear S. In camera coordinates,
    S_02=x/z-clip(x/z), S_12=y/z-clip(y/z); the rest of S is identity.
    Thus J(p) S equals the Jacobian at the bounded ratio and same z. Tiled
    takes world-space axes, so send R S R^T times those axes, R = R_wc.
    The operation changes the covariance, not the centre or depth ordering.
    """
    h, w = size
    rotation = T[:3, :3]
    points = (field["center"]-T[:3, 3]) @ rotation
    ratios = points[:, :2]/points[:, 2:].clip(min=.05)
    extent = np.array((w, h))
    focal = np.diag(K)[:2]
    lo = -(K[:2, 2]+.5+.15*extent)/focal
    hi = (1.15*extent-(K[:2, 2]+.5))/focal
    excess = ratios-np.clip(ratios, lo, hi)
    effective = field["orientation"].astype(float, copy=True)
    idx = np.flatnonzero((points[:, 2] > .05) & (excess != 0).any(axis=1))
    dz = rotation[:, 2] @ effective[idx]
    effective[idx] += (excess[idx] @ rotation[:, :2].T)[:, :, None]*dz[:, None, :]
    return dict(field, orientation=effective)


def center_diagnostic(field, query, radius=.30):
    """Opacity from points whose z is below radius at the central pixel."""
    from splatgain.tiled import project
    h, w = query.size
    data, _, ctx = project(field, query.K, query.pose)
    x, y, z, a, b, c, opacity = data[:, :7].T
    dx, dy = x-w//2, y-h//2
    q = (c*dx**2-2*b*dx*dy+a*dy**2)/(a*c-b*b)
    use = (z < radius) & (q <= 64.)
    alpha = np.exp(-.5*q[use])*opacity[use]
    off = ((x < 0) | (y < 0) | (x >= w) | (y >= h))[use]
    return dict(center_near=int(use.sum()), center_offscreen=int(off.sum()),
                opacity_near=float(1-np.prod(1-alpha)),
                opacity_offscreen=float(1-np.prod(1-alpha[off])),
                max_abs_x=float(np.max(np.abs(x[use]), initial=0)))


def audit(root, folder, names, device):
    from experiments.v3_map_seed import Tiled, SeedMap, arrays, evaluate, aggregate, pairs, queries, save
    maps = {name: arrays(SeedMap.load(folder/f"{name}.npz")) for name in names}
    engine = Tiled(device)
    packets, _ = pairs(root)
    rows = []
    for index, q in queries(root, packets):
        for name, field in maps.items():
            ref = None
            for renderer in ("raw", "bounded"):
                row = dict(index=index, branch=name, renderer=renderer,
                           status="missing_ref" if q.pose is None else "ok")
                if q.pose is not None:
                    tested = field if renderer == "raw" else bounded_field(field, q.K, q.pose, q.size)
                    values, ref = evaluate(engine, tested, q, ref)
                    row.update(**values, **center_diagnostic(tested, q))
                rows.append(row)
        print(index, len(rows), flush=True)
    template = next(r for r in rows if r["status"] == "ok")
    save(folder/"projection.csv", [{k: r.get(k, "") for k in template} for r in rows])
    save(folder/"projection_summary.csv", aggregate(rows, ["branch", "renderer"]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--names", nargs="+", default=["D0_k0", "D3_k64", "D4_k64", "D5_k32", "D5_k64"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    from experiments.v3_map_seed import setup
    setup()
    audit(a.root, a.folder, a.names, a.device)
