"""Verify complete optical counterfactuals and additive contribution identities on the calibration objects."""
import argparse
import math
import os
from pathlib import Path
from experiments.v7_results import read,verify_group,PUBLIC
from experiments.v7_protocol import PLACE,SEEDS
from experiments.v7_observed_check import ACTORS

ACTIONS=("before","camera","old","pose_old","new","pose_new","old_new","joint","relative","alignment")


def check(d,root,j):
    rows=read(d/f"observed_apply_{j}.csv")
    model={r["kind"]:r["weights"]for r in read(d/f"observed_fit_{j}_models.csv")}
    allocation=read(d/f"observed_share_{j}.csv")
    conditions=("motion","mixed")
    if root:
        verify_group(root,f"observed_apply_{j}",8)
        for records,word in ((rows,"apply"),(allocation,"share")):
            assert records==[r for s in PLACE for v in conditions for r in read(d/f"observed_{word}_{j}_{s}_{v}.csv")]
    index={(r["scene"],r["variant"],r["kind"],r["arm"]):r for r in rows}
    shares={(r["scene"],r["variant"],r["kind"]):r for r in allocation}
    assert len(rows)==len(index)==400 and len(shares)==len(allocation)==40
    for s in PLACE:
        for v in conditions:
            for a in ACTORS:
                q=shares[s,v,a]
                part=[index[s,v,a,t]for t in ACTIONS]
                assert q["model"]==model[a]and int(q["seed"])==j
                assert all(t["model"]==model[a]and int(t["seed"])==j for t in part)
                assert int(q["trust_changed"])==0 and float(q["render_residual"])<.001
                for t in part:
                    assert int(t["ok10"])-int(part[0]["ok10"])==int(t["gain"])-int(t["harm"])
                    assert int(t["valid"])>=sum(int(t[x])for x in ("ok10","miss","near"))
                    if t["arm"]in ("before","relative","alignment"):
                        original=index[s,v,"joint",t["arm"]]
                        assert all(original[k]==t[k]for k in ("ok10","miss","near","points"))
                    if t["arm"]in ("before","camera","old","pose_old","relative","alignment"):
                        assert part[0]["points"]==t["points"]
                for region in ("full","0","1","2","3"):
                    key="loss"if region=="full"else "region"+region
                    values=[float(t[key])for t in part]
                    for i,w in enumerate((1,2,4)):
                        guess=sum((values[k|w]-values[k])*(2 if k in (0,7^w)else 1)for k in range(8)if not k&w)/6.
                        code=f"full{i}"if region=="full"else f"act{i}_region{region}"
                        assert math.isclose(guess,float(q[code]),rel_tol=1.e-5,abs_tol=.003)
    for v in conditions:
        for a in ACTORS:
            block=[q for q in rows if q["kind"]==a and q["variant"]==v]
            def total(t,key):
                return sum(float(q[key])for q in block if q["arm"]==t)
            def change(key):
                return total("joint",key)-total("before",key)
            print(v,a,*[round(total(k,"loss"),4)for k in ("before","relative","alignment","camera","joint")],
                  *[int(change(k))for k in ("ok10","miss","near")],
                  *[round(sum(float(shares[s,v,a][f"full{h}"])for s in PLACE),4)for h in range(3)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root,opt.seed)
