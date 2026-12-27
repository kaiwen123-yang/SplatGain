"""Audit repeatability through the decoded field and actual paired query counts."""
import csv
import json
from pathlib import Path
import sys

STAGES = ("start","write","infer","rebuild","again")
KEYS = ("ok10_pct","ok2_pct","edge10_pct","miss_pct","mae_cm","close_pct",
        "r3_ok10_pct","r7_three_shape_pct","psnr","ssim","lpips")


def audit(root):
    def table(name):
        with (root/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    work,scored = table("repeats"),table("repeat_scores")
    assert len(work)==40 and len(scored) in (40,42)
    assert sum(int(r["views"]) for r in scored if r["arm"] in STAGES)==810
    pre = []
    if len(scored)==42:
        first, = table("preflight")
        trial,cold = (next(r for r in scored if r["arm"]==a) for a in ("pilot","cold"))
        assert (trial["map_id"],cold["map_id"])==(first["a"],first["b"])
        pre = [dict(bytes_different=sum(int(first[k]) for k in ("byte_dist","hdr_dist","digest_dist")),
                    changed=int(first["changed"]),net=int(cold["net"]),gained=int(cold["gained"]),
                    harmed=int(cold["harmed"]),delta={k:float(cold[k])-float(trial[k]) for k in KEYS})]
    frames = {(r["mode"],r["scene"],r["arm"]):r for r in scored}
    assert len(frames)==len(scored)
    for q in work:
        r = frames[q["mode"],q["scene"],q["arm"]]
        base = frames[q["mode"],q["scene"],"start"]
        assert r["map_id"]==q["map_id"]
        assert int(r["net"])==int(r["gained"])-int(r["harmed"])
        assert int(q["records"])*16+72==int(q["bytes"])
        assert all(r[k]==base[k] for k in ("valid","r3_count","r7_count","views"))
        assert abs(100*int(r["net"])/int(r["valid"])-float(r["ok10_pct"])+float(base["ok10_pct"]))<1.e-8
        if q["arm"]=="start":
            assert not any(int(q[k]) for k in ("byte_dist","hdr_dist","digest_dist","decisions","changed"))
    result = {}
    for a in STAGES[1:]:
        records = [r for r in work if r["arm"]==a]
        subset = [r for r in scored if r["arm"]==a]
        assert len(records)==len(subset)==8
        def delta(q,k):
            return abs(float(q[k])-float(frames[q["mode"],q["scene"],"start"][k]))
        result[a] = dict(max_abs_delta={k:max(delta(q,k) for q in subset) for k in KEYS},
                         transitions={k:sum(int(q[k]) for q in subset) for k in ("gained","harmed","net")},
                         max_mm=max(float(q["max_mm"]) for q in records),
                         total={k:sum(int(q[k]) for q in records)
                                for k in ("decisions","changed","changed_active","hdr_dist","xyz","scales")})
    return dict(preflight=pre,fields=len(scored),views=sum(int(r["views"]) for r in scored),stages=result)


if __name__=="__main__":
    assert __debug__
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3aq"
    print(json.dumps(audit(folder),indent=2,allow_nan=False))
