"""Same physical field, pinhole, cutoff, order, compositing and depth readout.

Use gsplat's differentiable projection CUDA primitive and an independent
PyTorch scan. The fused rasterizer is excluded here because it
truncates opacity and does not expose the same surface depth.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from experiments.v3_map_seed import SeedMap, arrays, pairs, poses, save, setup, observation
from experiments.v3_bench import reference_transform
from splatgain.v3b_map_projection import BoundedTiled, project_bounded
from splatgain.tiled import Tiled
from experiments.v3_map_projection import bounded_field


def skew(x):
    a, b, c = x.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(*x.shape[:-1], 3, 3)


def alternate(f, K, pose, size, pixels, upstream):
    """gsplat 1.5.3 projection with exactly the native discrete ray operator."""
    from gsplat.cuda._wrapper import proj
    device = "cuda"
    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    x = {name: tensor(f[name]).requires_grad_() for name in ("center", "log_scale", "opacity_logit", "rgb")}
    x["rotation"] = torch.zeros_like(x["center"], requires_grad=True)
    x["pose"] = torch.zeros(6, device=device, requires_grad=True)
    eye = torch.eye(3, device=device)
    R0 = tensor(pose[:3, :3].T)
    R = (eye+skew(x["pose"][3:])) @ R0
    p = (x["center"]-tensor(pose[:3, 3])) @ R.T+x["pose"][:3]
    axes = (R @ (eye+skew(x["rotation"])) @ tensor(f["orientation"]))*x["log_scale"].exp()[:, None]
    # Freeze depth order in FP64 for tied depths in the original map.
    raw_z = (f["center"]-pose[:3, 3]) @ pose[:3, 2]
    front = np.flatnonzero(raw_z > .05)
    indices = front[np.lexsort((f["ids"][front], raw_z[front]))]
    order = torch.as_tensor(indices, device=device)
    camera = tensor(K).clone()
    camera[:2, 2] += .5
    uv, covariance = proj(p[order][None], (axes[order] @ axes[order].transpose(-1, -2))[None],
                          camera[None], size[1], size[0])
    precision = torch.linalg.inv(covariance[0]+.09*eye[:2, :2])
    delta = tensor(pixels)[None, :, :]+.5-uv[0, :, None]
    q = ((delta @ precision)*delta).sum(-1)
    alpha = x["opacity_logit"][order, None].sigmoid()*torch.exp(-.5*q)
    alpha = torch.where(q <= 64., alpha, 0.)
    through = torch.cumprod(torch.cat((torch.ones_like(alpha[:1]), 1-alpha)), 0)
    weights = through[:-1]*alpha
    z = p[order, 2]
    surface = torch.cat([z, z.new_zeros(1)])[(through[1:] > .5).long().sum(0)]
    rgb = weights.T @ x["rgb"][order]+.05*through[-1, :, None]
    image = torch.cat((rgb, (weights.T @ z)[:, None], (1-through[-1])[:, None]), 1)
    (image*tensor(upstream)).sum().backward()
    grad = {key: val.grad.detach().cpu().numpy() for key, val in x.items()}
    return torch.cat([image, surface[:, None]], 1).detach().cpu().numpy(), grad


def select(f, K, T, size, limit):
    xyz = (f["center"]-T[:3, 3]) @ T[:3, :3]
    order = np.flatnonzero((xyz[:, 2] > .05) & (xyz[:, 2] <= .30))
    general = np.flatnonzero(xyz[:, 2] > .30)
    def uniform(ids, n):
        return ids[np.linspace(0, len(ids)-1, min(n, len(ids)), dtype=int)]
    near = uniform(order, limit//4)
    idx = np.sort(np.r_[near, uniform(general, limit-len(near))])
    return {key: x[idx] for key, x in f.items()}


def check(field, K, pose, size, engine, original, scene, index):
    f = select(field, K, pose, size, 4096)
    p, ids, ctx = project_bounded(f, K, pose, size)
    h, w = size
    uv = np.rint(p[:, :2]).astype(np.int64)
    inside = np.flatnonzero(((uv >= 0) & (uv < [w, h])).all(1))
    subset = inside[np.linspace(0, len(inside)-1, min(len(inside), 96), dtype=int)]
    if not len(subset):
        raise ValueError("no on-screen sample")
    pixels = np.unique(np.r_[uv[subset], [[w//2, h//2]]], axis=0)
    np.random.default_rng(119).shuffle(pixels)
    x, y = pixels.T
    d = np.random.default_rng(58).normal(size=(len(pixels), 5))
    upstream = np.zeros((*size, 5))
    upstream[y, x] = d
    a, grad, _ = engine(f, K, pose, size, upstream)
    before = original(bounded_field(f, K, pose, size), K, pose, size)[0]
    b, alt_grad = alternate(f, K, pose, size, pixels, d)
    if not np.isfinite(b).all() or not all(np.isfinite(v).all() for v in alt_grad.values()):
        raise FloatingPointError("invalid alternate output")
    delta = abs(a[y, x]-b)
    result = dict(scene=scene, index=index, points=len(f["ids"]), rays=len(pixels),
                  clamped=int((~ctx[4]).any(1).sum()),
                  prior_max=float(np.abs(before-a).max()), rgb_max=float(delta[:, :3].max()),
                  moment_max=float(delta[:, 3].max()), alpha_max=float(delta[:, 4].max()),
                  hard_mismatch=int((delta[:, 5] > 1.e-5).sum()), depth_max=float(delta[:, 5].max()))
    for name in grad:
        diff = grad[name]-alt_grad[name]
        result[name+"_relative_l2"] = float(np.linalg.norm(diff)/max(1.e-12, np.linalg.norm(grad[name])))
        result[name+"_grad_max"] = float(np.abs(diff).max())
    return result


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--tum", type=Path, required=True)
    arg.add_argument("--bench", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    opt = arg.parse_args()
    setup()
    torch.cuda.set_per_process_memory_fraction(.045)
    torch.backends.cuda.matmul.allow_tf32 = False
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
    from test_v3b_map_projection import sample
    engine, original = BoundedTiled("cuda"), Tiled("cuda")
    rows = [check(*sample(), engine, original, "synthetic", -1)]
    print(rows[-1], flush=True)
    for scene, indices in [("1_desk", (199, 239, 279)), ("1_xyz", (39, 399, 759)),
                           ("1_room", (39, 679, 1119)), ("2_desk", (39, 399, 2399)),
                           ("3_long_office_household", (39, 1239, 2479))]:
        root = opt.tum/f"rgbd_dataset_freiburg{scene}"
        packets, _ = pairs(root)
        gt = poses(root, [t for t, _, _ in packets])
        _, transform = reference_transform(packets, gt, None)
        f = arrays(SeedMap.load(opt.bench/f"{scene}_supplied"/"map.npz"))
        for i in indices:
            stamp = packets[i][0]
            if stamp not in gt:
                rows.append(dict.fromkeys(rows[0], "") | dict(scene=scene, index=i, rays=0))
                continue
            q = observation(root, packets[i], transform @ gt[stamp])
            rows.append(check(f, q.K, q.pose, q.size, engine, original, scene, i))
            print(rows[-1], flush=True)
    save(opt.output, rows)
