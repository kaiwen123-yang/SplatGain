"""Binary, paired structure editing with uncertain historical cameras (CPU only)."""
from pathlib import Path
import argparse
import json
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.section import Layer

SEEDS = (11, 29, 47)
RAYS = torch.linspace(-.72, .72, 48)
OFFSETS = torch.linspace(-.072, .072, 9)


def render(scene, view):
    """N x views x actions x pixels x [grey, depth moment]. Opaque near screen."""
    x, z, width, alpha, grey, back, detail = [p[:, None, None] for p in scene.T]
    v = view[..., None]
    dx = (RAYS - x - v/z) / width
    a = alpha * (-.5*dx.square()).exp() * (dx.abs() <= 3)
    # The edit is in front of a fixed textured wall. The screen masks both.
    wall = back + .12 * ((RAYS-v/2.7)*16 + detail).sin()
    plate = (RAYS-v/.72).abs() <= .17
    opacity = a[:, :, None] * a.new_tensor([0., 1.])[None, None, :, None]
    c = opacity * grey[:, :, None] + (1-opacity) * wall[:, :, None]
    d = opacity * z[:, :, None] + (1-opacity) * 2.7
    first = torch.where(opacity >= .5, z[:, :, None], 2.7)
    img = torch.stack((torch.where(plate[:, :, None], .24, c),
                       torch.where(plate[:, :, None], .72, d)/3), -1)
    return img, torch.where(plate[:, :, None], .72, first)


def make(seed, pairs, pose_std=.023):
    """Create both worlds from shared, independent-of-label nuisance draws."""
    rng = torch.Generator().manual_seed(seed)
    def uniform(*shape):
        return torch.rand(pairs, *shape, generator=rng)
    def normal(*shape):
        return torch.randn(pairs, *shape, generator=rng)
    scene = torch.stack((.08*uniform()-.04, 1.35+.8*uniform(), .018+.022*uniform(),
                         .51+.39*uniform(), .1+.8*uniform(), .24+.5*uniform(),
                         6.28*uniform()), 1)
    nominal = (.035+.345*uniform(3)) * (2*(uniform(3)>.5).float()-1)
    true = nominal + pose_std*normal(3)
    current, _ = render(scene, torch.zeros(pairs, 1))
    if not torch.equal(current[:, :, 0], current[:, :, 1]):
        raise AssertionError("uncovered current footprint")
    history, _ = render(scene, true)
    noise = .035*normal(3, 1, 48, 2)
    bad = (uniform(3, 1, 48, 1) < .12)
    observed = torch.where(bad, uniform(3, 1, 48, 2), history+noise)
    # Twins are adjacent. The reader gets no pair index or clean image.
    obs = dict(scene=scene.repeat_interleave(2, 0), nominal=nominal.repeat_interleave(2, 0),
               pixels=observed.transpose(1, 2).flatten(0, 1),
               current=current[:, 0].flatten(0, 1))
    return obs, torch.arange(2*pairs) % 2


def evidence(obs, offset=0.):
    """Return only quantities available before the edit, aligned per frame."""
    scene, view, pixels = (obs[k] for k in ("scene", "nominal", "pixels"))
    n, t = view.shape
    view = view+offset
    y, _ = render(scene, (view[:, :, None]+OFFSETS).flatten(1))
    y = y.reshape(n, t, len(OFFSETS), 2, len(RAYS), 2)
    sq = ((y-pixels[:, :, None, None])/.035).square()
    raw = .5*sq[:, :, 4].sum((-1, -2))
    cost = ((1+sq).sqrt()-1).sum((-1, -2)) + .5*(OFFSETS[None, None, :, None]/.023).square()
    best, idx = cost.min(2)
    def delta(x):
        return x[..., 0]-x[..., 1]
    energy = (y[:, :, 4, 0]-y[:, :, 4, 1]).square().sum((-1, -2))
    d = torch.stack((delta(raw), delta(cost[:, :, 4]), delta(best)), -1)
    feats = torch.cat((d.asinh()/4., best/100, OFFSETS[idx]/.072,
                       view[..., None]*2., energy[..., None]), -1)
    return feats, d


class Reader(nn.Module):
    """Same evidence and mean readout. Only attention mixes views before pooling."""
    def __init__(self, attention):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(9, 16), Layer(16, attention),
                                   Layer(16, attention), nn.Linear(16, 1))

    def forward(self, features):
        return self.model(features).squeeze(-1).mean(1)


def fit(features, labels, seed, attention):
    torch.manual_seed(seed)
    model = Reader(attention)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    gen = torch.Generator().manual_seed(seed+100)
    for _ in range(180):
        i = torch.randint(len(labels), (32,), generator=gen)
        loss = nn.functional.binary_cross_entropy_with_logits(model(features[i]), labels[i].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
    return model.eval()


def decisions(feats, d, models):
    out = dict(skip=torch.zeros(len(d), dtype=torch.bool), square=d[..., 0].sum(1)>0,
               robust=d[..., 1].sum(1)>0, profile=d[..., 2].sum(1)>0,
               vote=d[..., 2].sign().sum(1)>0)
    out.update({k:model(feats)>0 for k, model in models.items()})
    return out


def score(choice, y, grey_depth, first):
    wrong = choice != y
    err = (grey_depth[:, 0]-grey_depth[:, 1]).square().mean((1, 2))*wrong
    surface = (first[:, 0] != first[:, 1]).sum(1)*wrong
    return dict(correct=int((~wrong).sum()), extra=int((wrong & (y==0)).sum()),
                missed=int((wrong & (y==1)).sum()), bad_surface=int(surface.sum()),
                mse=float(err.double().mean()), bits="".join(map(str, choice.int().tolist())))


def compare(rows, weights):
    """Average seeds first. Bootstrap whole scene pairs with common resamples."""
    def losses(prefix):
        members = [v for k, v in rows.items() if k.split("_")[0]==prefix]
        bits = torch.tensor([[int(b) for b in row["bits"]] for row in members])
        wrong = (bits != torch.arange(len(weights)) % 2)
        return (wrong*weights.double()).mean(0).reshape(-1, 2).mean(1)
    indices = torch.randint(len(weights)//2, (4000, len(weights)//2),
                            generator=torch.Generator().manual_seed(2410))
    result = {}
    present = {k.split("_")[0] for k in rows}
    for a, b in (("profile","skip"), ("profile","robust"), ("attention","mlp"),
                 ("attention","profile"), ("mlp","profile")):
        if not {a, b} <= present:
            continue
        diff = losses(a)-losses(b)
        bounds = diff[indices].mean(1).quantile(torch.tensor([.025,.975], dtype=torch.double))
        result[a+"_minus_"+b] = dict(mean=float(diff.mean()), ci=bounds.tolist(),
                                      wins=int((diff<0).sum()), losses=int((diff>0).sum()))
    return result


@torch.no_grad()
def evaluate(obs, y, models):
    features, d = evidence(obs)
    swapped = torch.arange(len(y)) ^ 1
    cases = {"aligned":(features, d), "swap":(features[swapped], d[swapped]),
             "permutation":(features.flip(1), d.flip(1)), "bias":evidence(obs, .09)}
    choices = {k:decisions(*v, models) for k,v in cases.items()}
    query, first = render(obs["scene"], torch.full((len(y),1), -.46))
    images, depth = query[:, 0], first[:, 0]
    weights = (images[:, 0]-images[:, 1]).square().mean((1,2))
    rows = {k:{method:score(choice,y,images,depth) for method,choice in pred.items()}
            for k,pred in choices.items()}
    twins_equal = (obs["pixels"][::2] == obs["pixels"][1::2]).flatten(1).all(1)
    return dict(samples=len(y), pairs_without_signal=int(twins_equal.sum()),
                all_surface_rays=depth[:,0].numel(),
                differing_surface_rays=int((depth[:,0]!=depth[:,1]).sum()),
                mse_if_wrong=weights[::2].tolist(), cases=rows,
                paired=compare(rows["aligned"], weights))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output path")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, labels = make(2407, 512)
    feats, _ = evidence(train)
    models = {f"{name}_{seed}":fit(feats, labels, seed, name=="attention")
              for seed in SEEDS for name in ("mlp","attention")}
    test, y = make(2408, 256)
    result = dict(scope="synthetic paired horizontal sections, known candidate, CPU",
                  torch=str(torch.__version__), seeds=SEEDS, data=[2407,2408,2409],
                  params={k:sum(x.numel() for x in m.parameters()) for k,m in models.items()},
                  nominal=evaluate(test, y, models),
                  stress=evaluate(*make(2409, 256, .065), models))
    for name in ("nominal","stress"):
        print(name, result[name]["pairs_without_signal"])
        for k,r in result[name]["cases"]["aligned"].items():
            print(k, r["correct"], r["bad_surface"], r["mse"]*1e6)
        print(result[name]["paired"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result, f, allow_nan=False, separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    main()
