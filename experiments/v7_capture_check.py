"""Paired graph replay audit. Matching decisions and matching serialized maps are separate checks."""
import argparse
from pathlib import Path
import math
from statistics import mean,median
import os
import json
from experiments.v7_inner_check import validate_scores
from experiments.v7_protocol import PLACE,ORDER
from experiments.v7_results import PUBLIC,read,verify_group,sha

METHODS=("dynamic","static","graph")
NAMES=("protected",*(f"{v}_{j}"for j in range(3)for v in METHODS))


def check(d,root,family):
    tag=family.lower()
    stats=read(d/f"graph_packet_{tag}.csv")
    fields=read(d/f"graph_output_{tag}.csv")
    rows=read(d/f"graph_result_{tag}.csv")
    scores=validate_scores(rows,PLACE,NAMES)
    index={(r["scene"],r["arm"]):r for r in fields}
    elapsed={(r["scene"],int(r["round"]),r["method"]):r for r in stats}
    assert len(fields)==len(index)==40 and len(stats)==len(elapsed)==36
    assert len({r["model"]for r in stats})==1
    if root:
        verify_group(root,"graph_replay_"+tag,5)
        from experiments.v7_effects import model
        net,_=model(family)
        digest=net.verify("joint",11)[0]["weights"]
        assert digest==stats[0]["model"]
        assert rows==[q for s in PLACE for q in read(d/f"graph_result_{tag}_{s}.csv")]
    else:
        digest=stats[0]["model"]
    source={r["scene"]:r for r in read(d/"object_train_features.csv")}
    for i,s in enumerate(PLACE):
        if root:
            folder=root/"object_study/capture"/family/s
            meta=json.loads((folder/"sealed.json").read_text())
            assert [{k:str(x)for k,x in q.items()}for q in meta]==[index[s,a]for a in NAMES]
            assert all(sha(folder/(a+".sgx"))==index[s,a]["field"]for a in NAMES)
        assert index[s,"protected"]["field"]==source[s]["protected_sha"]
        for j in range(3):
            for pos,v in enumerate(METHODS):
                r=elapsed[s,j,v]
                assert int(r["order"])==(pos-j-2*((i-j)%4))%3
                assert r["family"]==family and int(r["queries"])==40*18*256
                assert 0<=int(r["changed"])<=int(r["queries"])
                assert float(r["estimate_s"])>0 and int(r["foreign"])>=0
                assert all(math.isfinite(float(r[k]))for k in ("maximum","mean","camera_mean","camera_max","worst_mean"))
                if j==0 and v=="dynamic":
                    assert int(r["changed"])==0 and float(r["worst_mean"])==0.
                a=index[s,v+"_"+str(j)]
                assert a["model"]==digest and a["source"]==source[s]["field_sha"]
                assert int(a["size"])==72+20*int(a["points"])
    for v in METHODS:
        pairs=[(elapsed[s,j,"dynamic"],elapsed[s,j,v])for s in PLACE for j in range(3)]
        changes=[int(b["changed"])for a,b in pairs]
        ratios=[float(a["estimate_s"])/float(b["estimate_s"]) for a,b in pairs]
        def gain(k):
            return [float(scores[s,f"{v}_{j}"][k])-float(scores[s,"dynamic_0"][k])for s in PLACE for j in range(3)]
        identical=sum(index[s,f"{v}_{j}"]["field"]==index[s,"dynamic_0"]["field"]for s in PLACE for j in range(3))
        print(family,v,"samples",len(pairs),"processes",max(int(b["foreign"])for a,b in pairs),
              "median_s",round(median(float(b["estimate_s"])for a,b in pairs),5),
              "paired",round(median(ratios),5),"edits",sum(changes),max(changes),
              "max_mean",max(float(b["worst_mean"]) for a,b in pairs),"equal",identical,
              "worst_abs",*[round(max(map(abs,gain(k))),7)for k in ("ok10_pct","obj3_hit","obj7_hit","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=ORDER)
    p.add_argument("--live",action="store_true")
    o=p.parse_args()
    root=Path(os.environ["SG_RUN"])if o.live else None
    check(root/"results" if root else PUBLIC,root,o.family)
