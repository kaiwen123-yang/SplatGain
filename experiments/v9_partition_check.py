"""Validate disjoint scene lists, counts, matched training histories and optimizer state records."""
from itertools import product
from math import isfinite
from statistics import mean
from experiments.v9_check import HERE,table,index
from experiments.v9_witness_check import SEGMENTS,LAPS

FIT=tuple(f"fit{i}_{j:02d}"for i in range(3)for j in range(20))
INTERNAL=tuple(f"fit{i}_{j:02d}"for i in range(3)for j in (22,23))
SOURCES=FIT+INTERNAL
MODELS=("conditional","plain","outer","pool")
SEEDS=("11","29","47")
SIZE=42989678


def verify():
    data=index(table(HERE/"options_write.csv"),"scene",[(SOURCES+SEGMENTS)])
    labels=index(table(HERE/"options_label.csv"),"scene",[SOURCES])
    for (s,),v in data.items():
        n=int(v["options"])
        assert 0<n<=8192 and n<=96*int(v["groups"])
        assert n==int(v["old"])+int(v["incoming"])-int(v["matched"])
        assert 0<=int(v["matched"])<=min(int(v["old"]),int(v["incoming"]))
        assert int(v["groups"])<=int(v["frames"]) and int(v["native_width"])==640
        if s in SOURCES:
            r=labels[s,]
            assert r["options"]==v["options"]and int(v["frames"])==12
            assert int(r["choices"])==9*sum(int(v[k])for k in ("old","incoming","matched"))
            assert int(r["positive"])+int(r["negative"])<=int(r["visible"])<=int(r["choices"])
    live=index(table(HERE/"partition_models.csv"),"kind seed",[MODELS,SEEDS])
    scores=index(table(HERE/"partition_train.csv"),"kind seed epoch",[MODELS,SEEDS,tuple(map(str,range(1,11)))])
    for (kind,seed),v in live.items():
        assert int(v["params"])==SIZE and int(v["names"])==92 and v["step"]=="600"
        assert int(v["optimized"])==(89 if kind=="conditional"else 86)
        assert int(v["state_bytes"])>2*int(v["model_bytes"])>8*SIZE
        prev=0.
        for j in range(1,11):
            q=scores[kind,seed,str(j)]
            assert all(isfinite(float(t))for k,t in q.items()if k!="kind")
            assert int(q["params"])==SIZE and int(q["step"])==j*60 and float(q["elapsed_s"])>prev
            assert (float(q["first_response_grad"])>0.)==(kind=="conditional")
            assert q["start_sum"]==scores["conditional",seed,"1"]["start_sum"]
            assert int(q["examples"])==sum(int(data[s,]["options"])for s in FIT)==46219
            assert 0<=float(q["chosen"])<=1 and 0<=float(q["check_chosen"])<=1
            prev=float(q["elapsed_s"])
    print("options",len(data),"labels",len(labels),"epochs",len(scores),"models",len(live))
    for kind in MODELS:
        rows=[scores[kind,s,"10"]for s in SEEDS]
        print(kind,*(round(mean(float(r[k])for r in rows),6)for k in ("loss","check_loss","check_action","check_pose")))
    return data


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
