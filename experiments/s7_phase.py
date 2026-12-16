"""Full-grid post-hoc check of the frozen S6 conditional substitutions.

Each joint intervention is local to ONE decision batch. No reference is passed
to the proposal generator. The published phase is (row=1, col=1), index 5.
"""
from argparse import ArgumentParser
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from splatgain.birth import MENU, apply
from splatgain.real.metrics import _edges


def phases(delta):
    if delta.ndim != 2 or any(size % 4 for size in delta.shape):
        raise ValueError("need complete 4x4 blocks")
    h, w = delta.shape
    return delta.reshape(h//4, 4, w//4, 4).sum((0, 2), dtype=np.int64).ravel()


def transition(old, new, ref, tol=.1):
    if old.shape != new.shape or old.shape != ref.shape:
        raise ValueError("unpaired images")
    valid = (ref > 0) & np.isfinite(ref)
    def correct(x):
        return (x > 0) & valid & (np.abs(x - ref) <= tol)
    return correct(new).astype(np.int8) - correct(old)


def describe(delta, accumulated):
    residual = delta - accumulated
    return dict(net=int(delta.sum()), additive=int(accumulated.sum()),
                interaction=int(residual.sum()), residual_l1=int(np.abs(residual).sum()),
                residual_rays=int(np.count_nonzero(residual)))


def report(old, new, target, edge, mask):
    d = transition(old, new, target)
    p = phases(d)
    valid = target > 0
    def near(z):
        return np.count_nonzero(valid & (z > 0) & (z < target - .1))
    record = dict(repair=int((d > 0).sum()), harm=int((d < 0).sum()), net10=int(p.sum()),
                  net5=int(transition(old, new, target, .05).sum()), edge=int(d[edge].sum()),
                  object_net="" if mask is None else int(d[mask].sum()),
                  near=int(near(new)-near(old)), miss=int(((new == 0) & valid).sum()
                                                       - ((old == 0) & valid).sum()),
                  **{f"p{i}": int(v) for i,v in enumerate(p)})
    return record, d


def groups(event, sparse, changes):
    sets = {"full": event["sites"]["full"], "fixed": event["sites"]["fixed"],
            "random": event["sites"]["fixed_random"], "sparse": sparse}
    for key, ids in sets.items():
        chosen = np.zeros(48, bool)
        chosen[np.asarray(ids, int)] = True
        if chosen.sum() != len(ids) or (key == "full" and (changes & ~chosen).any()):
            raise ValueError("changed an inactive cell or repeated a cell")
        yield key, chosen


def sealed(path):
    return json.loads((ROOT / "results" / (path + ".json")).read_bytes())


def evaluate(a):
    from experiments.s2_geometry import query_pose
    from experiments.s5_targets import room, Tiled, MultiDepth, lift, FOLDS, digest
    from experiments.s6_calls import protect, maps_for
    extras, sparse = sealed("s6/extra")["clips"], sealed("s6/sparse")["episodes"]
    calls, audit = sealed("s6/calls")["episodes"], sealed("s6/audit")["clips"]
    renderer = MultiDepth(Tiled(a.device, blur_var=.09))
    singles, joint = [], []
    for n in FOLDS:
        rec, seq, frames, batches = room(a.work, n)
        with np.load(a.work / f"s5/input01/{n}.npz", allow_pickle=False) as f:
            if (str(f["manifest"]) != seq.sha or f["ids"].tolist() != [digest(g) for _,g in batches]
                or digest(f["x"], f["t"], f["c"], f["r"]) != sealed("s5/inputs")["clips"][n]["hash"]):
                raise ValueError("frozen cohorts changed")
            radius = f["r"]
        final = batches[-1][0]
        for s in (11, 29, 47):
            key = f"{n}_{s}"
            with np.load(a.work / f"s6/call01/meeting_{key}.npz", allow_pickle=False) as f:
                if digest(f["changes"],f["swaps"],f["actions"]) != calls["meeting_"+key]["hash"]:
                    raise ValueError("frozen actions changed")
                policy = f["actions"]
            with np.load(a.work / f"s6/audit01/{key}.npz", allow_pickle=False) as f:
                saved, changed = f["values"], f["changed"]
                if digest(saved, changed) != audit[n][str(s)]["hash"]:
                    raise ValueError("reference receipt changed")
            states, terminal, axis = maps_for(batches, frames, policy[0], radius)
            for i, ((base, reg), q) in enumerate(zip(batches, seq.scoring(), strict=True)):
                if sum(f.time < q.time for f in frames) != 3*i+3 or q.size != (480, 640):
                    raise ValueError("unexpected query time or size")
                view = replace(q, pose=query_pose(q, rec, seq))
                truth = q.depth.astype(float)
                edge = _edges(truth, truth>0, .1)
                mask = None if q.mask is None else q.mask > 0
                event = extras[n][str(s)]["events"][i]
                chosen = sparse[key]["selection"]["positive"][i]
                for c, clock in enumerate(("arrival", "final")):
                    expire = c == 1 and i+1 < len(batches)
                    actions = np.stack([protect(p[i], radius[i], expire) for p in policy])
                    diff = (actions[1:] != actions[0])
                    np.testing.assert_array_equal(diff.T, changed[i,:,:,c])
                    if c:
                        g = lift(reg, base, final)
                        field = apply(final, np.where(g >= 0, 0, terminal), axis)
                    else:
                        field, g = states[i], reg
                    render = renderer.prepare(field, g, frames[3*i+2].pose[:3,:3], view)
                    old = render(background=actions[0])["keep"].copy()
                    head = dict(room=n, seed=s, query=q.uid, clock=clock)
                    arms = ("attention", "mlp")
                    isolated = [{}, {}]
                    check = np.zeros((48, 2), int)
                    for k in np.flatnonzero(diff.any(0)):
                        images = render(k, background=actions[0])
                        np.testing.assert_array_equal(images[MENU[actions[0,k]]], old)
                        for m in np.flatnonzero(diff[:,k]):
                            new = images[MENU[actions[1+m,k]]]
                            out, d = report(old, new, truth, edge, mask)
                            check[k,m] = out["p5"]
                            singles.append(dict(**head, model=arms[m], cell=k, before=actions[0,k],
                                                after=actions[1+m,k], **out))
                            isolated[m][k] = d
                    np.testing.assert_array_equal(check, saved[i,:,:,c,3])
                    for m, model in enumerate(arms):
                        for tag, use in groups(event, chosen, diff[m]):
                            active = np.flatnonzero(use & diff[m])
                            total = np.zeros_like(truth, dtype=np.int16)
                            for k in active:
                                total += isolated[m][k]
                            codes = np.where(use, actions[m+1], actions[0])
                            new = render(background=codes)["keep"] if len(active) else old
                            out, actual = report(old, new, truth, edge, mask)
                            joint.append(dict(**head, model=model, route=tag, selected=int(use.sum()),
                                              changed=len(active), rays=int((truth>0).sum()),
                                              edge_rays=int(edge.sum()),
                                              object_rays="" if mask is None else int((mask & (truth>0)).sum()),
                                              **out, **describe(actual, total)))
            print(key, len(singles), len(joint), flush=True)
    return singles, joint


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    one, many = evaluate(args)
    write(args.folder/"phase_single.csv", one)
    write(args.folder/"phase_joint.csv", many)
