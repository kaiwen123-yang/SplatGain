"""Seal the actual on-policy-prefix counterfactuals. Split before any fitting."""
import os
import torch
from experiments.v3v_roll import (SCENES, TRAIN, HIST, BANK, DATA, H, PUB, NAMES, key,
                                  charge, slots, publish, read, digest)


def validate_traces(traces):
    if len(traces) != len(H):
        raise ValueError("missing horizon")
    for h, choices in zip(H, traces, strict=True):
        if len(choices) != len(NAMES) or any(len(seq) != (h-3)//2 for seq in choices):
            raise ValueError("a follower did not reach its matched horizon")
        if not all(0 <= j < len(NAMES) for seq in choices for j in seq):
            raise ValueError("invalid action")


def pack():
    torch.set_num_threads(1)
    sig = key()
    rows, prefix = [], []
    x, y, role, decision = [], [], [], []
    for s in SCENES:
        d = HIST / "maps" / s / "joint_11"
        ref, = read(d / "sealed.csv")
        fit = s in TRAIN
        expected = slots(int(ref["writes"]), 96 if fit else 8)
        folder = BANK / s
        assert set(int(p.stem) for p in folder.glob("*.pt")) == set(expected)
        events = read(d / "events.csv")
        for t in expected:
            path = folder / f"{t}.pt"
            sample = torch.load(path, weights_only=True, map_location="cpu")
            i = sample["index"]
            assert sample["key"] == sig and t == sample["t"] and s == sample["scene"]
            assert sample["track"] == ref["track_sha"] and sample["source"] == events[t//2]["source"]
            assert int(events[t//2]["index"]) == i
            assert len(sample["later"]) == 15 and i < min(sample["later"])
            assert all((j+1)%40 for j in sample["later"]+[i])
            assert torch.equal(sample["feasible"], sample["x"]["eligible"])
            assert all(charge(p.long()) == 64 for p in sample["plans"])
            assert all(charge(p.long()) == 48 for p in sample["kept"])
            assert sample["outcomes"] == len(torch.unique(sample["kept"], dim=0))
            assert all(v.isfinite().all() for v in sample["x"].values())
            validate_traces(sample["future"])
            label = sample["y"]
            assert label.isfinite().all() and (label[..., 3].sum(-1) > 0).all()
            assert not label[0, ..., :3].any()
            hist = sample["previous"]
            info = dict(scene=s, role="train" if fit else "diagnostic", index=i, position=t)
            prefix.append(dict(**info, state=sample["prefix"], track=sample["track"],
                               source=sample["source"], outcomes=sample["outcomes"],
                               historical=NAMES[hist], file_hash=digest(path)))
            x.append(sample["x"])
            y.append(label.float())
            role.append(TRAIN.index(s) if fit else -1)
            decision.append(hist)
            for j, name in enumerate(NAMES):
                for k, h in enumerate(H):
                    l = label[j, k]
                    good, bad = l[:, :2].sum(0).long().tolist()
                    tr = sample["future"][k]
                    assert len(tr[j]) == (h-3)//2
                    rows.append(dict(**info, action=name, legal=int(sample["feasible"][j]),
                                     selected=int(j == hist), h=h, frame=sample["later"][h-1],
                                     valid=int(l[:, 3].sum()), corrected=good, lost=bad,
                                     edge=int(l[0, 3]), edge_fix=int(l[0, 0]), edge_loss=int(l[0, 1]),
                                     unique=int(sample["unique"][j, k].sum()), gain_m=float(l[:, 2].sum()),
                                     changed_followers=sum(a != b for a, b in zip(tr[j], tr[0], strict=True))))
    assert len(rows) == 320*8*4 and len(prefix) == 320
    assert [role.count(i) for i in (-1, 0, 1, 2)] == [32, 96, 96, 96]
    pack = dict(x={k:torch.stack([z[k] for z in x]) for k in x[0]}, y=torch.stack(y),
                part=torch.tensor(role), previous=torch.tensor(decision), key=sig)
    out = DATA / "output/v3v.pt"
    torch.save(pack, out.with_suffix(".partial"))
    os.replace(out.with_suffix(".partial"), out)
    publish(PUB, "prefixes", prefix)
    publish(PUB, "branches", rows)
    print("sealed", len(rows), len(prefix), sum(u["outcomes"] for u in prefix), digest(out))


if __name__ == "__main__":
    pack()
