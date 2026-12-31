"""Check every start, calibrated camera, endpoint and depth band against the sealed continuation."""
import argparse
import csv
import io
from itertools import product
from math import isfinite
from experiments.v9_psnr import pooled_psnr

from experiments.v8_check import HERE,table,index,check,FOLDS,CAMERAS,GEO

STEPS=("192","768","2304")
ACTIONS=("start",*("extra"+s for s in STEPS))
MODES=("base","range","turn","band","fixed","wide")


def verify():
    cost=index(table(HERE/"rangefit_cost.csv"),"mode fold step",[MODES,FOLDS,STEPS])
    rows=table(HERE/"rangefit_quality.csv")
    sub=table(HERE/"rangefit_bands.csv")
    assert len(rows)==360 and len(sub)==2520
    early=index(table(HERE/"horizon_quality.csv"),"method fold camera arm")
    names=("map","separate",*ACTIONS,*(a+"_mix_rgb"for a in ACTIONS))
    for mode in MODES:
        allrows=check([x for x in rows if x["method"]==mode],[x for x in sub if x["method"]==mode],names)
        for n,c in product(FOLDS,CAMERAS):
            for v in ACTIONS:
                a=allrows[n,c,v]
                b=allrows[n,c,v+"_mix_rgb"]
                assert all(a[k]==b[k]for k in GEO)
                if v=="start":
                    prev=early["small_pose",n,c,"n2304_mix_rgb"]
                    assert all(prev[k]==b[k] for k in (*GEO,"sse","fixed","broken"))
        for n in FOLDS:
            last=0.
            for step in STEPS:
                rec=cost[mode,n,step]
                assert int(rec["observations"])==(2280,2358,2310)[int(n)-1]
                assert float(rec["fit_s"])>last and float(rec["max_m"])<.70
                assert all(isfinite(float(val))for k,val in rec.items()if k!="mode")
                assert (float(rec["rms_m"])==0.)==(mode=="fixed")
                last=float(rec["fit_s"])
    return rows,sub


def summarize(rows,sub):
    totals=index(rows,"method camera fold arm")
    bands=index(sub,"method camera fold arm band")
    for mode,c,a in product(MODES,CAMERAS,ACTIONS):
        chosen=[totals[mode,c,n,a+"_mix_rgb"]for n in FOLDS]
        def total(k):
            return sum(int(q[k])for q in chosen)
        def rate(band):
            values=[bands[mode,c,n,a+"_mix_rgb",band]for n in FOLDS]
            return 100.*sum(int(v["ok10"])for v in values)/sum(int(v["valid"])for v in values)
        yield dict(mode=mode,camera=c,step=0 if a=="start"else int(a[5:]),
                   **{k:total(k)for k in (*GEO,"sse","channels","fixed","broken")},
                   **{k+"_pct":100.*total(k)/total("valid")for k in GEO[1:6]},
                   psnr=pooled_psnr(total("channels"),total("sse")),
                   **{k+"_10":rate(k)for k in ("near","mid","far","smooth","other")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    items=list(summarize(*verify()))
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(items[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    dest=HERE/"rangefit_summary.csv"
    raw=buf.getvalue().encode()
    if parser.parse_args().check:
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    print("verified continuation",len(items))
