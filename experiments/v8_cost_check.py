"""Recover one wall-clock per process and paired quality from its own output files."""
from collections import defaultdict
from itertools import product
from statistics import mean, median

from experiments.v8_check import HERE, ROOT, index, table
from experiments.v8_ray_check import check

TUM = ("1_desk", "1_desk2", "1_xyz", "1_room")
NAMES = ("go", "coarse", "short", "all")
QUALITY = ("ok10_pct", "ok2_pct", "miss_pct", "close_pct", "distant_pct", "psnr", "ssim", "lpips")
LOWER = {"miss_pct", "close_pct", "distant_pct", "lpips"}


def load(tag="budget", arms=NAMES, reps=tuple(map(str, range(4)))):
    clocks = index(table(HERE/f"{tag}.csv"), "scene arm rep", [TUM, arms, reps])
    names = ("compact", "separate", *(a+"_"+j for a,j in product(arms,reps)))
    scores = index(table(HERE/f"{tag}_score.csv"), "scene arm", [TUM, names])
    priors = {v["scene"]:v for v in table(ROOT/"v6/direct_pair.csv") if v["arm"]=="compact"}
    for s in TUM:
        check(scores,s,names,priors[s])
        assert len({clocks[s,a,j]["camera"] for a,j in product(arms,reps)}) == 1
    detail, unique = [], {}
    for j, a in product(reps, arms):
        rows = [clocks[s,a,j] for s in TUM]
        assert sorted(int(r["position"]) for r in rows) == [0,1,2,3]
        assert sum(int(r["writes"])for r in rows) == 418
        for k in ("process_s","peak_mib","cpu_s","gpu_j","samples","foreign","unknown","host_bytes"):
            assert len({v[k] for v in rows}) == 1
        u = rows[0]
        assert float(u["process_s"]) > 0 and float(u["peak_mib"]) > 0
        unique[a,j] = u
        vals = [scores[s, a+"_"+j] for s in TUM]
        assert sum(int(q["views"])for q in vals) == 81
        assert all(float(x["ready_s"]) <= float(u["process_s"]) for x in rows)
        assert len({r["map_id"] for r in rows}) == len(TUM)
        detail.append(dict(arm=a, rep=j, **{k:mean(float(v[k])for v in vals) for k in QUALITY},
                           **{k:float(u[k]) if u[k] else None for k in
                              ("process_s","peak_mib","cpu_s","host_bytes","gpu_j","foreign","unknown")},
                           field_bytes=sum(int(t["size"])for t in rows)))
    return clocks, scores, detail


def report(tag="budget", arms=NAMES, reps=tuple(map(str, range(4)))):
    clocks, scores, detail = load(tag, arms, reps)
    print("Medians for process cost. Means across the four sequences and complete repeats for quality.")
    base = {r["rep"]:r for r in detail if r["arm"]=="go"}
    for a in arms:
        values = [r for r in detail if r["arm"] == a]
        matched = [r for r in values if not any(x["foreign"] or x["unknown"] for x in (r,base[r["rep"]]))]
        print(a,"isolated",len(matched),"of",len(values))
        for label, data in (("all",values),("isolated",matched)):
            if not data or (len(matched)==len(values) and label=="isolated"):
                continue
            speed = [base[r["rep"]]["process_s"]/r["process_s"] for r in data]
            print(label,"times", [round(r["process_s"],3) for r in data],
                  "speed", [round(v,4) for v in speed],
                  "ratio_medians", round(median(base[r["rep"]]["process_s"] for r in data) /
                                        median(r["process_s"] for r in data),5))
            print("max MiB", max(r["peak_mib"]for r in data),
                  "max host MiB",round(max(r["host_bytes"] for r in data)/2**20,2),
                  "cost", [(k,round(median(r[k]for r in data),3)) for k in ("cpu_s","field_bytes","gpu_j")
                           if all(r[k] is not None for r in data)])
            print("quality", *(round(mean(r[k]for r in data),6) for k in QUALITY))
            if a != "go":
                passed=defaultdict(int)
                for r in data:
                    j = r["rep"]
                    for k in QUALITY:
                        for s in TUM:
                            d = float(scores[s,a+"_"+j][k])-float(scores[s,"go_"+j][k])
                            passed[k] += int((d <= 0) if k in LOWER else (d >= 0))
                print("non-worse sequence/repeat counts", *[passed[k] for k in QUALITY])
    return detail


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    report()
    if (HERE/"equity.csv").exists():
        report("equity", arms=("go","selected","capped","detail"))
    if (HERE/"complete.csv").exists():
        report("complete", arms=("go","joint","guard","unit"))
    if (HERE/"flow.csv").exists():
        report("flow", arms=("go","joint","unit","untouched"))
    if (HERE/"deployment.csv").exists():
        report("deployment", arms=("go","odds","outer","none"))
    if (HERE/"validation.csv").exists():
        report("validation", arms=("go","odds"),reps=tuple(map(str,range(8))))
