"""Replay real ledger rows after a pose change. Rank before opening new associations."""
import sys
from time import perf_counter

from experiments.v3t_replay import (BASE, OUT, Path, os, np, score, keep, verify, sha256,
                                    lru_cache, decompress, revise, publish, read)
from splatgain.v3i_fusion import back, Ledger
from splatgain.v3v_tube import priorities, sweep

PUB = Path(__file__).resolve().parents[1] / "results/v3v"
METHODS = ("uniform", "motion", "support", "transport", "anchor", "tube", "support_project",
           "tube_project", "support_replace", "oracle")
DENOMS = (8, 4, 2)


def run(n):
    root = Path(os.environ["COR"])/f"paths/{n}"
    meta, rows = verify(root)
    keys = keep(n)
    from experiments.v3v_resume import require_ledger
    require_ledger(n)
    hashes = {int(r["id"]): r["sha"] for r in rows}

    def poses(name):
        with np.load(root / name) as p:
            assert np.array_equal(p["ids"], keys)
            return dict(zip(p["ids"], p["poses"], strict=True))

    old, new = poses("prior.npz"), poses("track.npz")

    @lru_cache(maxsize=64)
    def frame(i):
        raw = decompress((root / "frames" / str(i)).read_bytes())
        assert sha256(raw).hexdigest() == hashes[i]
        return (np.frombuffer(raw, "u1", count=921600).reshape(480,640,3),
                np.frombuffer(raw, "<u2", offset=921600).reshape(480,640))

    records, audit = [], []
    for j, k in enumerate(keys[1::3]):
        with np.load(BASE / f"boards/{n}/input/ledger/{k}.npz") as z:
            ids, K = z["ids"], z["K"]
            assert ids[0] == k and set(ids) <= set(keys)
            before, stale, w, px = z["old"], z["stale"], z["old_weights"], z["old_pixels"]
            raw = frame(k)
            col, row = px[0] % 640, px[0] // 640
            uv = np.stack([col, row], 1).astype("i4")
            depth = raw[1][row, col].astype("f") * .001
            ref = np.c_[back(uv, depth, K), raw[0][row, col].astype("f")/255.].astype("f")
            count = len(ref)
            tie = np.random.default_rng([407,n,j]).permutation(count)
            # The transport state is the same one available to the old replay pipeline.
            start = perf_counter()
            estimate, gain, rule = priorities(ref[:,:3], before[:,:3], stale[:,:3], K, len(ids)-1)
            tube_rank = np.lexsort((tie, -rule["tube"]))
            quick = perf_counter() - start
            start = perf_counter()
            motion = score(ids, K, ref[None], old, new)
            share = w[1:].sum(0) / w.sum(0).clip(1.e-8)
            base_rank = np.lexsort((tie, -motion*(.2+share)))
            prev = perf_counter() - start
            ranks = dict(uniform=tie, motion=np.lexsort((tie,-motion)), support=base_rank,
                         transport=np.lexsort((tie,-rule["transport"])), anchor=np.lexsort((tie,-rule["anchor"])),
                         tube=tube_rank, support_project=base_rank, tube_project=tube_rank,
                         support_replace=base_rank)
            # Actually refold the nested top half selected by our new score.
            chosen = tube_rank[:(count+1)//2]
            frames = [frame(i) for i in ids]
            local = revise(list(ids), frames, old, new, K, uv[chosen])[2].fuse()[0]
            # Only now expose the held back full refold and affected assignments.
            pix, values, weight = z["pixels"], z["values"], z["weight"]
            assert np.array_equal(ref, values[0]) and np.array_equal(px[0], pix[0])
            full = Ledger(ids, pix, values, weight).fuse()[0]
            assert np.allclose(local, full[chosen], rtol=0., atol=3.e-6)
            changed = ((px != pix) & ((weight > 0) | (w > 0))).any(0)
            # Repeat the full virtual update on a pre-set sample of blocks.
            if j % 64 == 0:
                checks = revise(list(ids), frames, old, new, K, uv)
                for a, b in zip(checks[:3], (before, stale, full), strict=True):
                    assert np.array_equal(a.fuse()[0], b)
        truth = full[:,:3].astype(float)
        delta = stale[:,:3].astype(float) - truth
        sq0 = np.einsum("ij,ij->i", delta, delta)
        sq1 = ((estimate-truth)**2).sum(1)
        err = np.linalg.norm(stale[:,:3]-full[:,:3], axis=1)
        after = np.sqrt(sq1)
        assert np.all(sq1 + gain <= sq0 + 1.e-11)
        fixed, _ = sweep(ref[:,:3], truth, K, len(ids)-1)
        assert np.max(np.abs(fixed-truth)) < 1.e-10
        raw_error = np.linalg.norm(ref[:,:3]-full[:,:3], axis=1)
        color = np.mean(abs(stale[:,3:]-full[:,3:]), 1)
        raw_color = np.mean(abs(ref[:,3:]-full[:,3:]), 1)
        ranks["oracle"] = np.lexsort((tie,-err))
        audit.append(dict(fold=n, block=j, rows=count, picked=len(chosen),
                          moved=int((gain>0).sum()), full_rechecks=int(j%64==0),
                          worsened=int((sq1>sq0+1.e-11).sum()), max_gap=float((sq1+gain-sq0).max()),
                          stale_m=float(err.sum(dtype=float)), projected_m=float(after.sum()),
                          squared_m2=float(sq0.sum()), projected_m2=float(sq1.sum()),
                          guaranteed_m2=float(gain.sum()), anchor_only_m=float(raw_error.sum(dtype=float)),
                          support_s=prev, tube_s=quick))
        for method in METHODS:
            order = ranks[method]
            for d in DENOMS:
                selected = order[:(count+d-1)//d]
                un = order[len(selected):]
                residual, col_err, extra = err, color, 0
                if method.endswith("_project"):
                    residual, extra = after, int((gain[un]>0).sum())
                if method == "support_replace":
                    residual, col_err, extra = raw_error, raw_color, len(un)
                error = residual[un]
                records.append(dict(fold=n, block=j, method=method, denom=d, rows=count,
                    used=len(selected), extra=extra, error=float(error.sum(dtype=float)),
                    sq_error=float(np.square(error.astype(float)).sum()), over_cm=int((error>.01).sum()),
                    over_5cm=int((error>.05).sum()), over_10cm=int((error>.10).sum()),
                    over_20cm=int((error>.20).sum()), changed=int(changed.sum()),
                    covered=int(changed[selected].sum()), maximum=float(error.max()),
                    rgb=float(col_err[un].sum(dtype=float))))
        if j%100 == 0:
            print(n, j, "done", flush=True)
    assert len(audit) == meta["anchors"]
    publish(OUT, f"replay_{n}", records)
    publish(OUT, f"projection_{n}", audit)


def collect():
    rows = sum([read(OUT / f"replay_{i}.csv") for i in (1,2,3)], [])
    audit = sum([read(OUT / f"projection_{i}.csv") for i in (1,2,3)], [])
    assert len(audit) == 2316 and len(rows) == 2316*len(METHODS)*3
    results, verify_rows = [], []
    hist = read(PUB.parent / "v3u/revisit.csv")
    for n in ("1","2","3","0"):
        included = lambda r: n in ("0", r["fold"])
        test = [u for u in audit if included(u)]
        check = dict(fold=n, blocks=len(test), max_gap=max(float(x["max_gap"]) for x in test))
        for k in test[0]:
            if k not in ("block","fold","max_gap"):
                check[k] = sum(float(x[k]) for x in test)
        verify_rows.append(check)
        for method in METHODS:
            for d in DENOMS:
                sub = [u for u in rows if included(u) and u["method"] == method and int(u["denom"]) == d]
                assert len(sub) == len(test)
                def total(k):
                    return sum(float(x[k]) for x in sub)
                count = int(total("rows"))
                item = dict(fold=n, method=method, denom=d, blocks=len(sub), rows=count,
                         refolded=int(total("used")), other_touches=int(total("extra")),
                         mae_mm=total("error")*1000/count, rms_mm=1000*np.sqrt(total("sq_error")/count),
                         over_cm=int(total("over_cm")), over_5cm=int(total("over_5cm")),
                         over_10cm=int(total("over_10cm")), over_20cm=int(total("over_20cm")),
                         max_cm=max(float(x["maximum"]) for x in sub)*100, rgb_mae=total("rgb")/count,
                         coverage_pct=100*total("covered")/total("changed"))
                if method in ("uniform","motion","support"):
                    reference, = [r for r in hist if r["method"]==method and r["fold"]==n and int(r["denom"])==d]
                    assert all(abs(float(reference[k])-item[k]) < 1.e-7 for k in ("mae_mm","max_cm","over_cm","coverage_pct"))
                if n=="0" and d==4:
                    print(method, item["mae_mm"], item["over_5cm"], item["max_cm"], item["coverage_pct"])
                results.append(item)
    publish(PUB, "revisit", results)
    publish(PUB, "projections", verify_rows)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        run(int(sys.argv[1]))
