"""Read the true rendered maps. The relaxed optical objective alone does not certify image improvement."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group,subset
from experiments.v7_compare import SCENES

CASES=("half","strict","cross","clear","neural","conflict","shift","shuffled","uniform","anchored","prefer_rear")
WAYS=("linear","thick","binary","travel")
ARMS=("rgbd","strict","left","right",*(k+"_"+t for k in CASES for t in WAYS))


def check(d,root):
    subset(d,root,"riskblend",SCENES,("direct",),len(ARMS))
    if root:
        verify_group(root,"assay_riskblend",4)
        from splatgain.v7_lock import opacity
        from splatgain.v7_barrier import replace_opacity
        import numpy as np
    summary=read(d/"risk_cost.csv")
    assert len(summary)==44
    field={(r["scene"],r["arm"]):r for r in read(d/"riskblend_direct_maps.csv")}
    maps={(r["scene"],r["arm"]):r for r in read(d/"riskblend_direct.csv")}
    probes={(r["scene"],r["arm"]):r for r in read(d/"assay_riskblend.csv")}
    assert len(probes)==4*(4+len(ARMS))
    baseline={(r["scene"],r["arm"]):r for r in read(d/"reveal_direct.csv")}
    for s in SCENES:
        if root:
            folder=root/"riskblend/direct/maps"/s
            left=(folder/"left.sgx").read_bytes()
            assert [r for (scene,arm),r in probes.items()if scene==s]==[
                 dict(mode="direct",**t)for t in read(d/f"assay_riskblend_direct_{s}.csv")]
            assert [r for r in summary if r["scene"]==s]==read(d/f"risk_cost_{s}.csv")
        for a in ("rgbd","strict"):
            q=baseline[s,a+"_288"]
            assert all(q[k]==maps[s,a][k]for k in ("ok10","ok2","valid","miss","close","views","sse"))
        metrics={t["arm"]:t for t in summary if t["scene"]==s}
        assert tuple(metrics)==CASES
        n=int(field[s,"rgbd"]["points"])
        assert n==int(field[s,"strict"]["points"])
        for arm in ARMS:
            assert int(field[s,arm]["points"])==(n if arm in ("rgbd","strict")or arm.endswith("_travel")else 2*n)
            if root and arm not in ("rgbd","strict")and not arm.endswith("_travel"):
                current=(folder/(arm+".sgx")).read_bytes()
                a=opacity(current)
                assert replace_opacity(left,a)==current
                if arm.endswith("_binary"):
                    assert not np.logical_and(a[:n]>0,a[n:]>0).any()
                if arm=="left":
                    assert not a[n:].any()
                elif arm=="right":
                    assert not a[:n].any()
        for name,q in metrics.items():
            assert int(q["samples"])>=int(q["usable"])>0
            assert int(q["left"])==n and 0<=int(q["hard"])<=n and 0<=float(q["dose"])<=n
            if name not in ("half","shuffled","uniform"):
                assert 0<=int(q["opening"])<=int(q["usable"])and 0<=float(q["cost"])<=float(q["prior_cost"])*1.0005+.01
        assert metrics["strict"]["hard"]==metrics["shuffled"]["hard"]
        assert math.isclose(float(metrics["strict"]["dose"]),float(metrics["shuffled"]["dose"]),abs_tol=1.e-5)
    for name in ARMS:
        def stats(k):
            return round(mean(float(maps[s,name][k])for s in SCENES),6)
        for r,count in ((3,1214),(7,5870)):
            assert sum(int(probes[s,name][f"r{r}_n"])for s in SCENES)==count
        print(name,*[sum(int(probes[s,name][k])for s in SCENES)for k in ("r3_shape","r7_shape","r3_center")],
              *[stats(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
