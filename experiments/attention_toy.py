"""CPU-only algebra and signal-recovery diagnostic, not a mapping benchmark."""
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.attention import PoseContrastAttention


def batch(seed, count):
    g = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    n = 24
    cand = (torch.arange(n)[None] >= 16).repeat(count, 1)
    # Some candidates have a higher variance, indicated only by a noisy hint.
    noisy = cand & (normal(count, n) > 0)
    f = normal(count, n, 8)
    f[..., 0] += 2 * (2 * noisy.double() - 1)
    q = normal(count, 8)
    j = normal(count, n, 6)
    j[..., 0] = 1  # A shared offset cannot be removed by convex pooling alone.
    delta = normal(count, 6, 1) * 0.03
    target = normal(count, 1) * 0.05
    r = cand * target + normal(count, n) * (0.005 + 0.075 * noisy.double())
    shift = (j @ delta).squeeze(-1)
    return (q, f, r, j, ~cand, cand), shift, target


def shifted(x, shift):
    return (*x[:2], x[2] + shift, *x[3:])


def fit(model, mode, train):
    x, shift, y = train
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(60):
        opt.zero_grad()
        out = model(*shifted(x, shift), mode=mode)
        loss = (out.contrast.mean(-1, keepdim=True) - y).square().mean()
        loss.backward()
        opt.step()
    return model


def main():
    torch.set_num_threads(1)
    torch.manual_seed(709)
    base = PoseContrastAttention(8, 2).double()
    train = batch(710, 128)
    models = {m: fit(copy.deepcopy(base), m, train) for m in ("plain", "signed")}
    models.update(external=models["signed"], geometry=base)
    x, shift, target = batch(711, 512)
    out_path = ROOT / "results" / "attention_toy.json"
    report = dict(protocol="linear synthetic residuals only, no real geometry",
                  torch=str(torch.__version__), device="cpu", dtype="float64",
                  seeds=dict(init=709, train=710, test=711),
                  train_groups=128, test_groups=512, heads=2, width=8, pose_dim=6,
                  references=16, candidates=8, adam_steps=60, lr=0.01,
                  objective="mean head contrast vs planted scalar, MSE",
                  modes={})
    with torch.no_grad():
        shifted_x = shifted(x, shift)
        clean = {m: net(*x, mode=m) for m, net in models.items()}
        outs = {m: net(*shifted_x, mode=m) for m, net in models.items()}
        keep = torch.stack([out.valid for out in outs.values()]).all(0)
        if not keep.any():
            raise RuntimeError("No common support")
        report["common_valid"] = int(keep.sum())
        for m, out in outs.items():
            prediction = out.contrast.mean(-1, keepdim=True)
            report["modes"][m] = dict(
                valid=int(out.valid.sum()),
                rmse=float((prediction - target)[keep].square().mean().sqrt()),
                max_abs_shift=float((out.contrast - clean[m].contrast)[keep].abs().max()),
                max_abs_weight_jacobian=float((out.weights @ x[3])[keep].abs().max()))
        gap = float((outs["external"].state - outs["signed"].state).abs().max())
        report["signed_external_max_state_gap"] = gap
        if gap > 1e-10 or report["modes"]["signed"]["max_abs_shift"] > 1e-10:
            raise RuntimeError("Algebraic identity failed")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
