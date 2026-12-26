"""Materialize actual late-pose replay maps. Keep cameras and untouched shape fixed."""
import os
from pathlib import Path
from functools import lru_cache
import sys
import json
import tempfile
from hashlib import sha256

import numpy as np
from lz4.frame import decompress
from experiments.v3i_map import ledger_input, compact, package, shape
from experiments.v3j_protocol import verify, keep
from experiments.v3t_replay import score
from experiments.v3k_budget import admit
from splatgain.v3i_fusion import world, revise, back, Ledger
from splatgain.v3v_tube import priorities

C = Path(os.environ["COR"])
BASE = Path(os.environ["BASE"])
FIELDS = BASE / "fields"
ARMS = ("stale", "full", "support", "transport", "transport_project", "project",
        "tube_project", "single", "rigid")
REDUCED = ("stale", "full", "support", "transport", "transport_project")
NAMES = (*ARMS, *("limit_"+k for k in REDUCED))


def build(n):
    import torch
    torch.set_num_threads(1)
    root = C / f"paths/{n}"
    first = C / f"maps/{n}"
    store = BASE / f"boards/{n}/input/ledger"
    out = FIELDS / str(n)
    out.mkdir(exist_ok=True, parents=True)
    meta, rows = verify(root)
    hashes = {int(r["id"]):r["sha"] for r in rows}
    anchors, offsets, info = ledger_input(first/"ledger")
    assert anchors == keep(n)[1::3] and meta["poses"] == info["trajectory"]
    if all((out/a/"done.json").is_file() and (out/a/"field.npz").is_file() for a in NAMES):
        for name in NAMES:
            seal = json.loads((out/name/"done.json").read_text())
            assert seal["poses"]==meta["poses"] and seal["inputs"]==meta["inputs"]
            assert seal["fold"]==n and seal["version"]==name
        return
    from experiments.v3v_resume import require_ledger
    if require_ledger(n)!=store:
        raise ValueError("wrong ledger root")

    def cameras(name):
        with np.load(root / name) as z:
            assert np.array_equal(z["ids"], keep(n))
            return dict(zip(z["ids"], z["poses"], strict=True))

    @lru_cache(maxsize=48)
    def obs(i):
        raw = decompress((root / "frames" / str(i)).read_bytes())
        assert sha256(raw).hexdigest() == hashes[i]
        return (np.frombuffer(raw,"u1",count=921600).reshape(480,640,3),
                np.frombuffer(raw,"<u2",offset=921600).reshape(480,640))

    old, new = cameras("prior.npz"), cameras("track.npz")
    with np.load(first / "pairs.npz") as z:
        sites = z["ids"]
    with np.load(C / f"limit/{n}/maps/background.npz") as z:
        extra = len(z["center"])
    held = [0]
    selected = sha256()
    stats = {k: {"refolded": 0, "projected_extra": 0} for k in ARMS}
    with tempfile.TemporaryDirectory(dir=BASE / "tmp") as cache:
        slabs = {a:np.memmap(Path(cache)/a, dtype="f", mode="w+",
                 shape=(1250000 if a.startswith("limit_") else int(offsets[-1]),15)) for a in NAMES}
        for j, k in enumerate(anchors):
            lo, hi = offsets[j:j+2]
            with np.load(store / f"{k}.npz") as z:
                ids, K, T = z["ids"], z["K"], z["T"]
                src, prior, stale, w = z["old_pixels"][0], z["old"], z["stale"], z["old_weights"]
            assert ids[0] == k and set(ids) <= set(new) and np.array_equal(T, new[k])
            frames = [obs(i) for i in ids]
            u, v = src%640, src//640
            uv = np.c_[u,v].astype("i4")
            ref = np.c_[back(uv, frames[0][1][v,u].astype("f")*.001,K),
                        frames[0][0][v,u].astype("f")/255.].astype("f")
            projected, gain, scores = priorities(ref[:,:3], prior[:,:3], stale[:,:3], K, len(ids)-1)
            scores["support"] = score(ids,K,ref[None],old,new)*(.2+w[1:].sum(0)/w.sum(0).clip(1.e-8))
            tie = np.random.default_rng([407,n,j]).permutation(len(ref))
            budget = (len(ref)+3)//4
            chosen = {a:np.lexsort((tie,-scores[a]))[:budget] for a in ("support","transport","tube")}
            # Real source association, weight calculation and refolding. Rank decisions are closed.
            partial = {a:revise(list(ids),frames,old,new,K,uv[index])[2].check() for a,index in chosen.items()}
            initial, moved, full = revise(list(ids),frames,old,new,K,uv)[:3]
            assert np.array_equal(initial.fuse()[0],prior) and np.array_equal(moved.fuse()[0],stale)
            target, count, _ = full.check()
            axes, scales = shape(initial,T,K)
            original = compact(np.c_[world(stale[:,:3],T), axes.reshape(-1,9), scales,
                                     np.full(len(stale),np.log(9.)), stale[:,3:]], (w>0).sum(0))
            for a, index in chosen.items():
                assert np.allclose(partial[a][0], target[index], atol=3.e-6, rtol=0.)
                assert np.array_equal(partial[a][1],count[index])
            with np.load(first / f"pack/{j}.npz") as z:
                common = admit(z["grid"], sites[j])
            assert len(original)==hi-lo and max(common)<len(original)
            selected.update(common.astype("<i8").tobytes())
            begin = held[-1]
            end = begin + len(common)
            held.append(end)
            assert end + extra <= 1250000
            for a in ARMS:
                block = original.copy()
                pts = stale.copy()
                if a == "single":
                    pts = ref.copy()
                    block[:,14] = 1
                elif a == "rigid":
                    pts = prior.copy()
                elif a == "full":
                    pts = target.copy()
                    block[:,14] = count
                    stats[a]["refolded"] += len(pts)
                mask = np.zeros(len(pts), bool)
                if a.endswith("project"):
                    pts[:,:3] = projected
                    mask = gain > 0
                mode = a.removesuffix("_project")
                if mode in chosen:
                    sel = chosen[mode]
                    pts[sel], block[sel,14] = partial[mode][:2]
                    mask[sel] = False
                    stats[a]["refolded"] += len(sel)
                stats[a]["projected_extra"] += int(mask.sum())
                block[:,:3] = world(pts[:,:3],T)
                block[:,11:14] = pts[:,3:]
                slabs[a][lo:hi] = block
                if a in REDUCED:
                    dest = slabs["limit_"+a][begin:end]
                    dest[:] = block[common]
                    dest[:,7:9] += .5*np.log(len(block)/len(common))
            if j%100 == 0:
                print(n, j, hi, flush=True)
        expected = json.loads((C / f"limit/{n}/maps/limit_ddd/done.json").read_text())
        assert expected["ids"] == selected.hexdigest()
        for a in NAMES:
            reduced = a.startswith("limit_")
            bounds = held if reduced else offsets
            meta_out = dict(inputs=meta["inputs"], poses=meta["poses"], fold=n,
                            ids=selected.hexdigest() if reduced else "all",
                            **stats[a.removeprefix("limit_")])
            package(out/a, slabs[a][:bounds[-1]], bounds, [new[i] for i in anchors], meta_out, a)


if __name__ == "__main__":
    build(int(sys.argv[1]))
