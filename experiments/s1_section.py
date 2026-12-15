"""Small controlled experiment. This is a 1D projection model, not a SLAM benchmark."""
import argparse
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.section import SectionModel, joint, remaining

ACTIONS = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
RAYS = torch.linspace(-1., 1., 24)
SEEDS = (11, 29)
STEPS, BATCH = 120, 32


def render(scene, x, edits, view=0.):
    # Sorted near to far. Slot 3 (zero-based) is an old, locally movable point.
    center, scale, depth, opacity, color = scene.unbind(1)
    ones = torch.ones_like(edits[:, 0])
    mask = torch.stack((edits[:, 0], ones, edits[:, 1], ones, ones), dim=1)
    pos = center + (.065*x[:, :1]+view)/depth
    pos = pos + .10*x[:, 1:] * x.new_tensor([0., 0., 0., 1., 0.])
    radius = (RAYS[None, :, None]-pos[:, None])/scale[:, None]
    alpha = (mask*opacity)[:, None]*torch.exp(-.5*radius.square())
    through = torch.cat((torch.ones_like(alpha[:, :, :1]), 1.-alpha), 2).cumprod(-1)
    values = torch.stack((color, depth/2.), dim=2)
    return (through[:, :, :-1]*alpha) @ values + through[:, :, -1:] * x.new_tensor([.1, 0.])


def inputs(scene, observed):
    """All five possible components are known. True edit mask is unavailable here."""
    n = len(scene)
    zero = torch.zeros(n, 2)
    base = render(scene, zero, zero)
    r = (observed-base).flatten(1)
    A, B = [], []
    for unit in torch.eye(2):
        step = (.001*unit).expand(n, 2)
        A.append(((render(scene, step, zero)-render(scene, -step, zero))/.002).flatten(1))
        B.append((render(scene, zero, unit.expand(n, 2))-base).flatten(1))
    A, B = torch.stack(A, 2), torch.stack(B, 2)
    features = torch.cat((RAYS.expand(n, -1)[..., None], base, r.reshape(n, 24, 2),
                          A.reshape(n, 24, 4), B.reshape(n, 24, 4)), dim=2)
    return dict(r=r, A=A, B=B, features=features)


def batch(seed, n):
    gen = torch.Generator().manual_seed(seed)
    def u(k):
        return torch.rand(n, k, generator=gen)
    center = u(5)*.2 + torch.tensor([-.40, -.68, .2, -.12, .49])
    depth = u(5)*.10 + torch.tensor([.70, .9, 1.1, 1.35, 1.65])
    scene = torch.stack((center, .09+.12*u(5), depth, .29+.51*u(5), .15+.75*u(5)), dim=1)
    group = torch.arange(n) % 4
    pose, birth = group >= 2, group % 2 == 1
    x = 2*u(2)-1
    x[:, 0] = x[:, 0].sign()*(.55+.55*x[:, 0].abs())*pose
    x[:, 1] *= .7
    label = torch.randint(1, 4, (n,), generator=gen)*birth
    clean = render(scene, x, ACTIONS[label])
    observed = clean + torch.randn(clean.shape, generator=gen)*.014
    # Sparse photometric and depth outliers, shared by every comparison.
    observed = observed + ((u(24) < .10)[..., None]*(u(48).view(n, 24, 2)-.5)*.9)
    return inputs(scene, observed), dict(scene=scene, label=label, group=group, x=x)


def fixed(obs, mode):
    r, A, B = obs["r"], obs["A"], obs["B"]
    w = torch.ones_like(r)
    damping = r.new_full((len(r), 2), .05)
    if mode == "robust":
        g, x = joint(r, A, B, ACTIONS, w, damping)
        diff = remaining(r, A, B, ACTIONS, g/.025, x)
        w = torch.rsqrt(1.+(diff/.05).square())
    return joint(r, A, B, ACTIONS, w, damping, preselect=mode=="preselect")


def fit(data, seed, mode):
    obs, ref = data
    torch.manual_seed(seed)
    model = SectionModel(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    gen = torch.Generator().manual_seed(seed+100)
    model.train()
    for _ in range(STEPS):
        idx = torch.randint(len(ref["x"]), (BATCH,), generator=gen)
        logits, x = model({k:v[idx] for k,v in obs.items()}, ACTIONS)
        y = ref["label"][idx]
        error = x[torch.arange(BATCH), y]-ref["x"][idx]
        loss = F.cross_entropy(logits, y) + error.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
    return model.eval()

@torch.no_grad()
def score(ref, pred):
    logits, sol = pred
    label = ref["label"]
    scene = ref["scene"]
    choice = logits.argmax(1)
    x = sol[torch.arange(len(label)), choice]
    truth = render(scene, ref["x"], ACTIONS[label], view=.125)
    estimate = render(scene, x, ACTIONS[choice], view=.125)
    per = (truth-estimate).square().mean((1, 2))
    if not torch.isfinite(per).all():
        raise ArithmeticError("Nonfinite reconstruction")
    def summary(mask):
        wrong = ACTIONS[choice[mask]]-ACTIONS[label[mask]]
        return dict(n=int(mask.sum()), mse=float(per[mask].double().mean()),
                    exact=int((choice[mask]==label[mask]).sum()),
                    extra=int((wrong>0).sum()), missed=int((wrong<0).sum()),
                    shift_mae=(x[mask]-ref["x"][mask]).abs().double().mean(0).tolist())
    return dict(all=summary(label>=0), groups={k:summary(ref["group"]==i)
                for i,k in enumerate(("old", "missing", "pose", "pose_missing"))},
                choices=choice.tolist(), sq_errors=per.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = batch(2207, 512)
    obs, test = batch(2208, 256)
    rows = {}
    def report(name, pred, params):
        row = score(test, pred)
        rows[name] = dict(parameters=params, **row)
        print(name, params, row["all"], flush=True)
    for mode in ("preselect", "fixed", "robust"):
        report(mode, fixed(obs, mode), 0)
    for seed in SEEDS:
        for mode in ("direct", "mlp_solve", "no_state", "joint"):
            model = fit(train, seed, mode)
            count = sum(v.numel() for v in model.parameters())
            with torch.no_grad():
                report(f"{mode}_{seed}", model(obs, ACTIONS), count)
                if mode == "joint":
                    report(f"no_pair_{seed}", model(obs, ACTIONS, independent=True), count)
    result = dict(scope="1D synthetic grey and depth moment only, not real mapping or timing",
                  torch=str(torch.__version__), seeds=SEEDS, steps=STEPS, batch_size=BATCH,
                  train_seed=2207, test_seed=2208, actions=ACTIONS.tolist(), rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
