"""S8 structure supervision. Use the same bridge folds, networks and optimizer."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_bridge_fit import (
    BATCH, STEPS, SEEDS, WindowNet, analytic, extract, inverse_loss, split,
)

METHODS = ("mlp", "plain", "signed")


def load_votes(folder, frozen, rooms):
    lookup = {}
    for room in np.unique(rooms):
        with (folder/f"{room}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if room != row["room"] or row["frozen"] in lookup:
                    raise ValueError("duplicate or mismatched label")
                lookup[row["frozen"]] = row
    if set(frozen) != set(lookup):
        raise ValueError("labels and windows disagree")
    ordered = [lookup[key] for key in frozen]
    if [r["room"] for r in ordered] != list(rooms):
        raise ValueError("inconsistent room order")
    votes = torch.tensor([[float(r[f"vote{i}"]) for i in range(4)] for r in ordered])
    return votes


def classification(pred, votes):
    logp = pred.logits.log_softmax(dim=-1)
    return -(votes*torch.where(votes > 0, logp, 0.)).sum(dim=-1).mean()


def train(gram, legal, target, votes, mode, seed):
    torch.manual_seed(seed)
    net = WindowNet(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    gen = torch.Generator().manual_seed(7300+seed)
    batches = torch.randint(len(gram), (STEPS, BATCH), generator=gen)
    for ids in batches:
        pred = net(gram[ids], legal[ids])
        loss = inverse_loss(pred, target[ids]) + classification(pred, votes[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        fit = net(gram, legal)
        values = dict(inverse=float(inverse_loss(fit, target)),
                      structure=float(classification(fit, votes)))
    return net.eval(), values


def fit(packet, folder):
    with np.load(packet, allow_pickle=False) as bank:
        rooms, frozen = bank["room"], bank["frozen"]
        gram = torch.from_numpy(bank["gram"]).float()
        legal = torch.from_numpy(bank["legal"])
        targets = torch.from_numpy(bank["dx"]).float()
    votes = load_votes(folder/"labels", frozen, rooms)
    if (votes[~legal] != 0).any():
        raise ValueError("unavailable proposal has positive credit")
    names = ["analytic"] + [f"{m}_{s}" for s in SEEDS for m in METHODS]
    sealed = np.full((len(rooms), len(names), 9), np.nan)
    sealed[:, 0] = extract(analytic(gram, legal))
    stats = []
    for held in np.unique(rooms):
        ids, test = split(rooms, held)
        for seed in SEEDS:
            for mode in METHODS:
                net, loss = train(gram[ids], legal[ids], targets[ids], votes[ids], mode, seed)
                stats.append(dict(held=str(held), train=np.unique(rooms[ids]).tolist(),
                                  mode=mode, seed=seed, train_loss=loss,
                                  supervised=int((votes[ids].sum(1) > 0).sum()),
                                  parameters=sum(p.numel() for p in net.parameters())))
                with torch.no_grad():
                    pred = net(gram[test], legal[test])
                    sealed[test, names.index(f"{mode}_{seed}")] = extract(pred)
        print("held", held, flush=True)
    if not np.isfinite(sealed).all():
        raise ValueError("incomplete predictions")
    with (folder/"decisions.npz").open("xb") as f:
        np.savez(f, frozen=frozen, names=np.array(names), actions=sealed)
    with (folder/"fits.json").open("x", encoding="utf-8") as f:
        json.dump(dict(steps=STEPS, batch=BATCH, stats=stats), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.packet, args.folder)
