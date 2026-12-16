"""Fit on four spaces and seal proposals on the fifth. No query or renderer."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.bridge_profile import WindowNet, analytic, inverse_loss
from splatgain.window import LIMIT

SEEDS = (11, 29, 47)
METHODS = ("mlp", "plain", "signed", "off", "wrong")
STEPS = 120
BATCH = 24


def train(gram, legal, target, mode, seed):
    torch.manual_seed(seed)
    net = WindowNet(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    gen = torch.Generator().manual_seed(7300+seed)
    batches = torch.randint(len(gram), (STEPS, BATCH), generator=gen)
    for ids in batches:
        pred = net(gram[ids], legal[ids])
        loss = inverse_loss(pred, target[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        final = float(inverse_loss(net(gram, legal), target))
    return net.eval(), final


def extract(pred):
    choice = pred.logits.argmax(1)
    dx = pred.solution.correction[torch.arange(len(choice)), choice]
    return np.column_stack((choice.numpy(), np.clip(dx.detach().numpy(), -LIMIT, LIMIT)))


def split(rooms, held):
    train_ids = np.flatnonzero(rooms != held)
    test_ids = np.flatnonzero(rooms == held)
    if len(test_ids) != 48 or len(train_ids) != 192 or len(np.unique(rooms[train_ids])) != 4:
        raise ValueError("invalid physical-space split")
    return train_ids, test_ids


def fit(packet, folder):
    with np.load(packet, allow_pickle=False) as bank:
        rooms, frozen = bank["room"], bank["frozen"]
        gram = torch.from_numpy(bank["gram"]).float()
        legal = torch.from_numpy(bank["legal"])
        # Only the training index slice is passed to the optimizer.
        targets = torch.from_numpy(bank["dx"]).float()
    names = ["analytic"] + [f"{m}_{s}" for s in SEEDS for m in METHODS]
    sealed = np.full((len(rooms), len(names), 9), np.nan)
    sealed[:, 0] = extract(analytic(gram, legal))
    stats = []
    for room in np.unique(rooms):
        ids, test = split(rooms, room)
        for seed in SEEDS:
            for mode in ("mlp", "plain", "signed"):
                net, loss = train(gram[ids], legal[ids], targets[ids], mode, seed)
                stats.append(dict(held=str(room), train=np.unique(rooms[ids]).tolist(),
                                  mode=mode, seed=seed, train_loss=loss,
                                  parameters=sum(p.numel() for p in net.parameters())))
                with torch.no_grad():
                    for route in (("full", "off", "wrong") if mode == "signed" else ("full",)):
                        p = net(gram[test], legal[test], route)
                        name = f"{mode if route == 'full' else route}_{seed}"
                        sealed[test, names.index(name)] = extract(p)
        print("held", room, flush=True)
    if not np.isfinite(sealed).all():
        raise ValueError("unfilled or non-finite prediction")
    folder.mkdir(exist_ok=True, parents=True)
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
