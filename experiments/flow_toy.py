"""Synthetic conditional flow matching for a yaw/translation ambiguity."""
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.flow import (ConditionalField, X_SCALE, YAW_SCALE, conditional_path,
                            energy_score, integrate, reference_path)

M = 79
CUES = (-1.0, 0.0, 1.0)


def data(n, seed):
    g = torch.Generator().manual_seed(seed)
    cue = torch.tensor(CUES).repeat_interleave(n).unsqueeze(-1)
    positive = torch.rand(cue.shape, generator=g) < 0.5 + 0.3 * cue
    sign = 2.0 * positive.float() - 1.0
    mean = sign * torch.tensor([1., -0.75]) + cue * torch.tensor([0.15, 0.20])
    return cue, mean + 0.18 * torch.randn(mean.shape, generator=g), positive[:, 0]


def fit(cue, target):
    torch.manual_seed(913)
    model = ConditionalField()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    g = torch.Generator().manual_seed(914)
    t0 = perf_counter()
    for step in range(1400):
        idx = torch.randint(len(target), (256,), generator=g)
        source = torch.randn(256, 2, generator=g)
        t = torch.rand(256, 1, generator=g)
        x, v = conditional_path(source, target[idx], t)
        if step == 1100:
            opt.param_groups[0]["lr"] = 0.0008
        loss = (model(x, t, cue[idx]) - v).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 and perf_counter() - t0 > 110:
            raise TimeoutError("CPU fit exceeded the diagnostic time budget")
    print(f"CPU fit completed in {perf_counter() - t0:.2f} seconds")
    return model.eval()


def gaussian(y, z):
    cov = torch.cov(y.T)
    return y.mean(0) + z @ torch.linalg.cholesky(cov).T


def baselines(train, cue, z, u):
    c, y, labels = train
    normal, mixture = torch.empty_like(z), torch.empty_like(z)
    for level in CUES:
        a, b = c[:, 0] == level, cue[:, 0] == level
        normal[b] = gaussian(y[a], z[b])
        # Extra labels only at fit time, no test label is ever used for sampling.
        mix = labels[a].float().mean()
        mixture[b] = torch.where(u[b] < mix,
                                 gaussian(y[a & labels], z[b]),
                                 gaussian(y[a & ~labels], z[b]))
    return normal, mixture


def evaluate(draws, cue, target):
    scores = energy_score(draws, target)
    ordered = draws.sort(dim=1).values
    lo, hi = ordered[:, 3], ordered[:, 75]  # 72/(79+1) marginal coverage
    inside = ((target >= lo) & (target <= hi)).float()
    scale = torch.tensor([YAW_SCALE, X_SCALE])
    row = dict(energy=float(scores.mean()),
               coverage90_yaw_x=inside.mean(0).tolist(),
               width90_rad_m=((hi - lo).mean(0) * scale).tolist(),
               by_cue={})
    for level in CUES:
        mask = cue[:, 0] == level
        row["by_cue"][str(level)] = dict(
            energy=float(scores[mask].mean()),
            coverage90_yaw_x=inside[mask].mean(0).tolist(),
            positive_yaw_fraction=float((draws[mask, :, 0] > 0).float().mean()))
    return row


def main():
    torch.set_num_threads(1)
    train = data(1024, 911)
    cue, truth, _ = data(384, 912)
    field = fit(*train[:2])
    g = torch.Generator().manual_seed(915)
    source = torch.randn(len(truth), M, 2, generator=g)
    uniform = torch.rand(len(truth), M, 1, generator=g)
    side = cue[:, None].expand(-1, M, -1)
    with torch.no_grad():
        normal, mix = baselines(train, cue, source, uniform)
        draws = {"single_gaussian": normal, "train_label_mixture": mix}
        for steps in (4, 16):
            draws[f"flow_{steps}"] = integrate(field, source, side, steps)
        # Local chart scores are meaningful here because all yaw angles are small.
        max_angle = max(float(x[..., 0].abs().max()) * YAW_SCALE
                        for x in [source, truth, train[1], *draws.values()])
        if not max_angle < 1:
            raise RuntimeError("Unexpected chart excursions")
        x, v = conditional_path(source[:12, 0].double(), truth[:12].double(),
                                torch.full((12, 1), 0.37, dtype=torch.float64))
        ref_error = 0.
        for k in range(12):
            rx, rv = reference_path(source[k, 0].numpy(), truth[k].numpy(), 0.37)
            ref_error = max(ref_error, float((x[k] - torch.from_numpy(rx)).abs().max()),
                            float((v[k] - torch.from_numpy(rv)).abs().max()))
        if ref_error > 1e-10:
            raise RuntimeError("Vectorized geometry and reference disagree")
        report = dict(scope="Synthetic yaw/world-x distribution only", torch=str(torch.__version__),
                      device="cpu", threads=1, train_count=len(train[0]), test_count=len(cue),
                      seeds=dict(train=911, test=912, init=913, pairs=914, ensembles=915),
                      steps=1400, minibatch=256, ensemble_size=M, max_abs_yaw_rad=max_angle,
                      reference_max_error=ref_error, params=sum(p.numel() for p in field.parameters()),
                      methods={k: evaluate(d, cue, truth) for k, d in draws.items()})
        # Equal-weight strata, independent held-out cases, fixed fitted models.
        # Does not capture variation due to refitting on another training sample.
        gap = (energy_score(draws["flow_16"], truth) - energy_score(mix, truth)).double()
        se = torch.stack([gap[cue[:, 0] == level].var() / (cue[:, 0] == level).sum()
                          for level in CUES]).sum().sqrt() / len(CUES)
        report["flow16_minus_label_mixture"] = dict(
            paired_energy_difference=float(gap.mean()), stratified_conditional_se=float(se),
            normal_approx_ci95=[float(gap.mean() - 1.96 * se), float(gap.mean() + 1.96 * se)])
    dest = ROOT / "results" / "flow_toy.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in report["methods"].items():
        print(name, row["energy"], row["coverage90_yaw_x"])


if __name__ == "__main__":
    main()
