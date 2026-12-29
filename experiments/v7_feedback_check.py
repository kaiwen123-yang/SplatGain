"""Role-class checks and paired changes at a common set of ray packets."""
from pathlib import Path
import os
import argparse
from statistics import mean
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_feedback_grid import INPUT,FRAMES,MODEL,CASES
from experiments.v7_protocol import SEEDS,PLACE


def check(d,root,family,j):
    name=f"feedback_{family.lower()}_{j}"
    prefix="aperture"if family=="K"else "observed"
    weights={q["kind"]:q["weights"]for q in read(d/f"{prefix}_fit_{j}_models.csv")}
    data=read(d/(name+".csv"))
    assert len(data)==4*2*sum(map(len,CASES.values()))
    index={(q["scene"],q["variant"],q["kind"],q["method"]):q for q in data}
    assert len(index)==len(data)
    if root:
        verify_group(root,name,4)
        assert data==[r for s in PLACE for r in read(d/f"{name}_{s}.csv")]
    for (s,v,actor,method),r in index.items():
        assert s in PLACE and v in INPUT and method in CASES[actor]
        assert int(r["seed"])==j and r["model"]==weights[actor]and r["family"]==family
        first=index[s,v,actor,"live"]
        for k,num in (("layer",3),("cause",4)):
            assert float(r[k+"_valid"])==sum(float(r[k+"_n"+str(i)])for i in range(num))<=len(FRAMES)*2048
            assert all(float(r[k+"_hit"+str(i)])<=float(r[k+"_n"+str(i)])for i in range(num))
            assert r[k+"_valid"]==index[s,v,"joint","live"][k+"_valid"]
            assert float(r[k+"_tv"])<=float(r[k+"_valid"])+.001
            if method=="live":
                assert float(r[k+"_tv"])==float(r[k+"_flips"])==0.
        if method in ("physical","camera","previous","insert","move","mute","final"):
            assert float(r["prior_change"])<1.e-6
        if method=="final":
            for term in ("prior","middle","updated","old","birth","pose"):
                assert float(r[term+"_change"])<1.e-6
        if actor=="outer"or method=="mute":
            assert float(r["middle_size"])==0.
        if method=="move":
            assert abs(float(r["middle_size"])-float(first["middle_size"]))<1.e-6
    for actor,opts in CASES.items():
        for flag in opts:
            for v in INPUT:
                rows=[index[s,v,actor,flag]for s in PLACE]
                def total(k):
                    return sum(float(r[k])for r in rows)
                def recall(k,n):
                    return mean(total(k+"_hit"+str(i))/total(k+"_n"+str(i))
                         for i in range(n)if total(k+"_n"+str(i))>0.)
                print(actor,flag,v,round(recall("cause",4),6),round(recall("layer",3),6),
                  *[int(total(h+"_flips"))for h in ("cause","layer")],
                  *[round(total(h+"_tv")/total(h+"_valid"),7)for h in ("cause","layer")],
                  round(total("pose_mm")/4.,5),round(total("old_change")/4.,7))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=MODEL)
    p.add_argument("seed",choices=SEEDS,type=int)
    p.add_argument("--live",action="store_true")
    args=p.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    check(root/"results"if root else PUBLIC,root,args.family,args.seed)
