"""Three-dimensional gauge ambiguity and a fixed historical camera, synthetic only."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.anisotropic import Gaussians, Pinhole, render, rigid, rotation_vector

DTYPE = torch.float64
CAMERA = Pinhole(20, 16, 18., 18., 9.5, 7.5)
SEED, PAIRS, STEPS = 2657, 16, 4
NOISE, RIDGE = .003, .005
HISTORY = torch.tensor([.21, .04, .01, .014, -.048, .01], dtype=DTYPE)
HISTORIES = torch.stack((HISTORY, HISTORY.new_tensor([.12, -.14, 0., -.029, -.025, .008]),
                         HISTORY.new_tensor([-.15, .11, 0., .018, .038, -.012])))
QUERY = torch.tensor([-.25, -.02, .03, -.02, .055, -.01], dtype=DTYPE)
BIAS = torch.tensor([.025, 0., 0., 0., .01, 0.], dtype=DTYPE)
METHODS = ("camera_only", "map_only", "joint", "anchor", "biased", "swapped", "free")


def sample(seed):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, generator=gen, dtype=DTYPE)

    # Preserve a nonzero depth gap at the derivative check point.
    n = 12
    i = torch.arange(n, dtype=DTYPE)
    z = (1.12 + .11*i)[torch.randperm(n, generator=gen)] + .04*rand(n)
    center = torch.stack(((i % 4-1.5)*.20*z, (i//4-1.)*.23*z, z), -1)
    center = center + torch.cat((.08*(rand(n, 2)-.5), z.new_zeros(n, 1)), -1)
    scale = (.8+.4*rand(n, 3)) * z.new_tensor([.16, .094, .046])
    field = Gaussians(torch.arange(n), center, rotation_vector(1.5*(rand(n, 3)-.5)),
                      scale.log(), 1.4+rand(n), .1+.8*rand(n, 3))
    direction = torch.nn.functional.normalize(rand(2, 3)-.5, dim=1)
    delta = torch.cat((.02*direction[0], .015*direction[1]))
    noise = NOISE * torch.randn(2, CAMERA.height*CAMERA.width*4, generator=gen, dtype=DTYPE)
    return field, delta, noise


def vector(image):
    # Non-physical noise is added *after* forming the synthetic depth moment.
    return torch.cat((image.rgb.flatten(), image.depth_moment.flatten()/3))


def derivative_check(field):
    """Check all 6 + 12*13 columns on RGB and the depth moment independently."""
    def fn(x):
        d = x[6:].reshape(-1, 13)
        varied = Gaussians(field.ids, field.center+d[:, :3],
                           rotation_vector(d[:, 3:6]) @ field.orientation,
                           field.log_scale+d[:, 6:9], field.opacity_logit+d[:, 9],
                           field.rgb+d[:, 10:])
        out = render(varied, rigid(x[:6]), CAMERA)
        return torch.cat((out.rgb.flatten(), out.depth_moment.flatten()))

    size = 6 + 13*len(field.ids)
    base = field.center.new_zeros(size)
    step = 1.e-6
    # Chunk forward-mode basis vectors to bound peak workspace.
    eye = torch.eye(size, dtype=base.dtype)
    def jvp(v):
        return torch.func.jvp(fn, (base,), (v,))[1]
    ad = torch.vmap(jvp, chunk_size=8)(eye)
    fd = torch.stack([(fn(h)-fn(-h))/(2*step) for h in eye*step])
    error = (ad-fd).abs()
    torch.testing.assert_close(ad, fd, atol=1.e-7, rtol=1.e-6)
    indices = torch.arange(6, size).reshape(-1, 13)
    groups = dict(translation=torch.arange(3), rotation=torch.arange(3, 6),
                  center=indices[:, :3], orientation=indices[:, 3:6],
                  log_scale=indices[:, 6:9], opacity_logit=indices[:, 9], rgb=indices[:, 10:])
    pixels = CAMERA.width*CAMERA.height
    return dict(columns=size, step=step, scalar_checks=error.numel(),
                max_abs={k:dict(rgb=float(error[idx, :3*pixels].max()),
                                moment=float(error[idx, 3*pixels:].max()))
                         for k, idx in groups.items()})


def unpack(x, method):
    """Order the free coordinates as current camera, map, historical camera."""
    zero = x.new_zeros(6)
    camera = zero if method == "map_only" else x[:6]
    update = zero if method == "camera_only" else x[:6] if method == "map_only" else x[6:12]
    return camera, update


def predict(field, x, method, history_pose=HISTORY):
    current, update = unpack(x, method)
    transform = rigid(update)
    a = vector(render(field, rigid(current).compose(transform), CAMERA))
    if method in ("camera_only", "map_only", "joint"):
        return a
    history = rigid(history_pose)
    if method == "biased":
        history = history.compose(rigid(BIAS))
    if method == "free":
        history = history.compose(rigid(x[12:]))
    b = vector(render(field, history.compose(transform), CAMERA))
    return torch.cat((a, b))


def linearize(field, x, method, history_pose=HISTORY):
    def both(v):
        y = predict(field, v, method, history_pose)
        return y, y
    return torch.func.jacfwd(both, has_aux=True)(x)


def ranks(field):
    out = {}
    for method, size in (("joint", 12), ("anchor", 12), ("free", 18)):
        jac, _ = linearize(field, field.center.new_zeros(size), method)
        sv = torch.linalg.svdvals(jac)
        out[method] = dict(rank=int((sv > sv.max()*1.e-9).sum()), singular_values=sv.tolist())
    return out


def solve(field, method, current, historical, history_pose=HISTORY):
    """Four relinearizations with a fixed quadratic penalty on the absolute chart."""
    size = {"camera_only": 6, "map_only": 6, "free": 18}.get(method, 12)
    x = field.center.new_zeros(size)
    y = current if method in ("camera_only", "map_only", "joint") else torch.cat((current, historical))
    for _ in range(STEPS):
        jac, estimate = linearize(field, x, method, history_pose)
        x = torch.linalg.solve(jac.T @ jac + RIDGE*torch.eye(size, dtype=x.dtype),
                               jac.T @ (y-estimate+jac@x))
    return unpack(x, method)


def score(field, estimate, truth):
    camera, block = map(rigid, estimate)
    ref_camera, ref_block = map(rigid, truth)
    trial = render(field, rigid(QUERY).compose(block), CAMERA)
    ref = render(field, rigid(QUERY).compose(ref_block), CAMERA)
    valid = (trial.surface_depth > 0) | (ref.surface_depth > 0)
    match = valid & ((trial.surface_depth-ref.surface_depth).abs() < .05)
    offset = block.apply(field.center)-ref_block.apply(field.center)
    cos = ((camera.rotation.T @ ref_camera.rotation).trace()-1)/2
    return dict(center_mm=float(offset.norm(dim=1).mean()*1000),
                translation_mm=float((camera.translation-ref_camera.translation).norm()*1000),
                rotation_deg=float(torch.rad2deg(cos.clamp(-1, 1).acos())),
                query_rgb_mse=float((trial.rgb-ref.rgb).square().mean()),
                query_depth5_over_union=float(match.sum().double()/valid.sum()),
                query_valid_union=int(valid.sum()), query_matches=int(match.sum()))


def combine(field, proposals):
    """Choose the central proposal by displacement of old centres, without query access."""
    points = torch.stack([rigid(block).apply(field.center) for _, block in proposals])
    distances = (points[:, None]-points[None, :]).norm(dim=-1).mean(-1)
    medoid = int(distances.sum(1).argmin())
    average = torch.stack([torch.stack(p) for p in proposals]).mean(0)
    return medoid, float(distances.max()*1000), {"average": average, "medoid": proposals[medoid]}


def consensus(field, seed, truth, current, first):
    """Matched three-anchor controls. One faulty anchor rotates over the 16 pairs."""
    gen = torch.Generator().manual_seed(seed+1000)
    noise = NOISE*torch.randn(2, len(current), dtype=DTYPE, generator=gen)
    pool = [first]
    for pose, perturbation in zip(HISTORIES[1:], noise, strict=True):
        history = vector(render(field, rigid(pose).compose(rigid(truth[1])), CAMERA))+perturbation
        pool.append([solve(field, mode, current, history, pose) for mode in ("anchor", "biased")])
    rows = {}
    for fault, failed in (("clean", []), ("one", [(seed-SEED) % 3]), ("all", [0, 1, 2])):
        selected, spread, estimates = combine(field, [p[int(i in failed)] for i, p in enumerate(pool)])
        rows[fault] = dict(failed=failed, selected=selected, spread_mm=spread,
                           **{k:score(field, estimate, truth) for k, estimate in estimates.items()})
    return rows


def run_pair(seed):
    """Paired states have the exact same noisy current input, shared history noise."""
    field, delta, noise = sample(seed)
    zero = torch.zeros_like(delta)
    truth = {"pose": (delta, zero), "map": (zero, delta)}
    current = [vector(render(field, rigid(c).compose(rigid(m)), CAMERA))+noise[0]
               for c, m in truth.values()]
    if not torch.equal(*current):
        raise AssertionError("current frames differ")
    history = {k: vector(render(field, rigid(HISTORY).compose(rigid(m)), CAMERA))+noise[1]
               for k, (_, m) in truth.items()}
    rows, anchors = {}, {"pose": [], "map": []}
    for method in METHODS:
        if method in ("camera_only", "map_only", "joint"):
            single = solve(field, method, current[0], None)
            estimates = dict.fromkeys(truth, single)
        else:
            estimates = {name:solve(field, method, current[0], history[other if method == "swapped" else name])
                         for name, other in (("pose", "map"), ("map", "pose"))}
        rows[method] = {name:score(field, estimate, truth[name]) for name, estimate in estimates.items()}
        if method in ("anchor", "biased"):
            for name in truth:
                anchors[name].append(estimates[name])
    extra = {name:consensus(field, seed, target, current[0], anchors[name]) for name, target in truth.items()}
    shift = rigid(delta).apply(field.center)-field.center
    return dict(seed=seed, delta=delta.tolist(), identical_current=True, ranks=ranks(field), rows=rows,
                current_lower_bound_mm=float(shift.norm(dim=1).mean()*500), consensus=extra)


def summarize(pairs):
    result = {}
    for method in METHODS:
        result[method] = {}
        for group in ("pose", "map", "both"):
            cases = ("pose", "map") if group == "both" else (group,)
            rows = [pair["rows"][method][case] for pair in pairs for case in cases]
            result[method][group] = {k:sum(row[k] for row in rows)/len(rows) for k in rows[0]}
    return result


def summarize_consensus(pairs):
    result = {}
    for fault in ("clean", "one", "all"):
        rows = [row[fault] for pair in pairs for row in pair["consensus"].values()]
        result[fault] = dict(selected_fault=sum(r["selected"] in r["failed"] for r in rows),
                             mean_spread_mm=sum(r["spread_mm"] for r in rows)/len(rows))
        for key in ("average", "medoid"):
            result[fault][key] = {k:sum(r[key][k] for r in rows)/len(rows) for k in rows[0][key]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check = derivative_check(sample(SEED)[0])
    print(check, flush=True)
    pairs = [run_pair(SEED+i) for i in range(PAIRS)]
    summary = summarize(pairs)
    for method, values in summary.items():
        print(method, values["both"])
    result = dict(scope="Synthetic dense anisotropic RGB and depth moment, global rigid block only",
                  torch=str(torch.__version__), dtype=str(DTYPE), device="cpu", seed=SEED, n_pairs=PAIRS,
                  steps=STEPS, ridge=RIDGE, noise_std=NOISE, histories=HISTORIES.tolist(), query=QUERY.tolist(),
                  bias=BIAS.tolist(), camera=vars(CAMERA), derivatives=check, mean=summary,
                  current_lower_bound_mm=sum(p["current_lower_bound_mm"] for p in pairs)/len(pairs),
                  consensus=summarize_consensus(pairs), pairs=pairs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
