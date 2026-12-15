"""Follow-up with fresh synthetic sections. Only the message path changes."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.s1_section import batch, fixed, fit, score, SEEDS, STEPS, BATCH, ACTIONS
from splatgain.section import FACTORS


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    training = batch(2307, 512)
    obs, test = batch(2308, 256)
    rows = {}
    for mode in ("fixed", "robust"):
        rows[mode] = dict(parameters=0, **score(test, fixed(obs, mode)))
    for seed in SEEDS:
        for mode in ("joint", "mlp_solve", *FACTORS):
            model = fit(training, seed, mode)
            with torch.no_grad():
                row = score(test, model(obs, ACTIONS))
            count = sum(p.numel() for p in model.parameters())
            rows[f"{mode}_{seed}"] = dict(parameters=count, **row)
            print(mode, seed, row["all"], flush=True)
    return dict(scope="post-hoc message-path comparison on fresh synthetic sections",
                torch=str(torch.__version__), seeds=SEEDS, steps=STEPS, batch_size=BATCH,
                train_seed=2307, test_seed=2308, actions=ACTIONS.tolist(), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("choose a fresh output")
    result = run()
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with opts.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
