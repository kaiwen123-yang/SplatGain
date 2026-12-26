"""Partition DDD-relative gain inside and outside the old repair target, after sealing."""
from pathlib import Path
import csv
from experiments.v3h_stream_report import publish


def split(r):
    """Counts share the same DDD and target set for each scene and seed."""
    within = int(r["recovered_only_here"]) - int(r["recovered_only_direct"])
    total = int(r["improves_direct"])-int(r["worsens_direct"])
    return dict(target=int(r["target"]),restored=int(r["restored"]),within=within,
                outside=total-within,net=total,
                direct_restored=int(r["restored"])-within)


if __name__=="__main__":
    p = Path(__file__).resolve().parents[1]/"results/v3v"
    with (p/"regions.csv").open() as f:
        raw = list(csv.DictReader(f))
    rows = []
    for subset in ("dev","train"):
        for arm in sorted({r["arm"] for r in raw}):
            chosen = [r for r in raw if r["split"]==subset and r["arm"]==arm]
            a = [split(r) for r in chosen]
            counts = {k:sum(v[k] for v in a) for k in a[0]}
            assert counts["within"]+counts["outside"]==counts["net"]
            assert all(q["direct_restored"]>=0 and q["restored"]<=q["target"] for q in a)
            total = sum(int(r["valid"]) for r in chosen)
            rows.append(dict(split=subset,arm=arm,pairs=len(chosen),all_pixels=total,**counts,
                             avg_pp=sum(100*q["net"]/int(r["valid"]) for r,q in zip(chosen,a,strict=True))/len(a)))
        assert len({r["direct_restored"] for r in rows if r["split"]==subset})==1
    publish(p,"repair_split",rows)
    print([r for r in rows if r["arm"]=="vjoint"])
