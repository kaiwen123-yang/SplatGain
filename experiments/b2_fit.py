"""Fit tiny cross-scene models. NumPy weights are stored as plain JSON."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.b2.network import MODES, init, forward, choose
from splatgain.b2.features import KEEP

SEED = 2207
STEPS = 160


def read_scene(folder):
    rows = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            rows.append({k: z[k] for k in ("f", "edges", "attrs", "interaction", "m")})
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def fit(d, mode):
    # All objective weights and normalization scales fixed before test evaluation.
    params = {k: torch.nn.Parameter(torch.from_numpy(v)) for k, v in init(SEED).items()}
    optimizer = torch.optim.AdamW(list(params.values()), lr=.008, weight_decay=.003)
    tensors = [torch.tensor(d[k], dtype=torch.long if k == "edges" else torch.float32)
               for k in ("f", "edges", "attrs", "m", "interaction")]
    f, edges, attrs, m, pairs = tensors
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        pm, pp = forward(f, edges, attrs, params, mode, torch)
        loss = torch.nn.functional.smooth_l1_loss(pm, m, beta=2.)
        if mode == "interaction":
            loss = loss + .5 * torch.nn.functional.smooth_l1_loss(pp, pairs, beta=1.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 3.)
        optimizer.step()
    return {k: v.detach().numpy() for k,v in params.items()}


def validate(p, mode, test):
    args = [test[k].astype("int64" if k == "edges" else "float32") for k in ("f", "edges", "attrs")]
    m, pairs = forward(*args, p, mode)
    ref = forward(*map(torch.from_numpy, args),
                  {k: torch.from_numpy(v) for k,v in p.items()}, mode, torch)
    max_error = 0.
    for a, b in zip([m, pairs], ref):
        if a.size:
            np.testing.assert_allclose(a, b.numpy(), rtol=3e-5, atol=3e-5)
            max_error = max(max_error, float(abs(a-b.numpy()).max()))
    for a, b, e, c, d in zip(m, pairs, args[1], *ref):
        order = np.arange(len(a))
        np.testing.assert_array_equal(choose(a, e, b, KEEP, order),
                                      choose(c.numpy(), e, d.numpy(), KEEP, order))
    report = dict(numpy_max_error=max_error, marginal_mae=float(np.mean(abs(test["m"]-m))),
                  zero_mae=float(np.mean(abs(test["m"]))))
    if mode == "interaction":
        report.update(interaction_mae=float(np.mean(abs(test["interaction"]-pairs))),
                      zero_interaction_mae=float(np.mean(abs(test["interaction"]))),
                      pair_sign_on_nonzero=float(np.mean(np.sign(test["interaction"][test["interaction"] != 0])
                                                    == np.sign(pairs[test["interaction"] != 0]))))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("work/b2/labels"))
    parser.add_argument("--out", type=Path, default=Path("results/b2/models"))
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for source, target in [("bonn","vista"), ("vista","bonn")]:
        train = read_scene(a.labels/source)
        for mode in MODES:
            params = fit(train, mode)
            name = f"{source}_{mode}"
            meta = dict(mode=mode, trained_on=source, seed=SEED, steps=STEPS,
                        train_events=len(train["m"]), train_sha256=sha256(
                            b"".join(v.tobytes() for v in train.values())).hexdigest())
            path = a.out/(name+".json")
            path.write_text(json.dumps(dict(**meta, weights={k:v.tolist() for k,v in params.items()}),
                                       allow_nan=False, separators=(",", ":"))+"\n", encoding="utf8")
            row = validate(params, mode, read_scene(a.labels/target))
            report[name] = dict(**meta, eval_on=target, **row)
            print(name, row, flush=True)
    (a.out/"audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
