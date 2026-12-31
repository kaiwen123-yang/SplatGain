"""Recompute the repeated entire-process, resource and thin-section comparisons."""
import argparse
from itertools import product
from statistics import mean
from unittest.mock import patch
from experiments import v8_color_clock_check as original
from experiments.v8_check import HERE,table
from experiments.v8_cost_check import load,TUM
from experiments.v8_joint_check import output

ARMS=("go","mass","vector","context","mild","lean")
RUNS=tuple(map(str,range(8)))
PERM=(ARMS,("lean","context","mass","go","vector","mild"),
      ("mild","vector","go","mass","lean","context"),("vector","mild","context","lean","mass","go"))


def verify():
    clocks,scores,detail=load("context_clock",ARMS,RUNS)
    assert len(clocks)==192 and len(scores)==200 and len(detail)==48
    order=list(dict.fromkeys((r["rep"],r["arm"])for r in table(HERE/"context_clock.csv")))
    values={(r["arm"],r["rep"]):r for r in detail}
    for i,j in enumerate(RUNS):
        seq=PERM[i%4]if i<4 else PERM[i%4][::-1]
        assert order[6*i:6*i+6]==[(j,a)for a in seq] and abs(seq.index("go")-seq.index("mass"))==1
        for a in ARMS:
            items=[clocks[s,a,j]for s in TUM]
            assert [r["scene"]for r in sorted(items,key=lambda r:int(r["position"]))]==list(TUM[i%4:]+TUM[:i%4])
            for r in items:
                assert int(r["width"])==160 and int(r["samples"])>0
                assert 0<=int(r["active"])<=int(r["points"])
                assert float(r["new_s"])+float(r["context_s"])<=float(r["extra_s"])+1.e-6
                assert float(r["extra_s"])<=float(r["mapping_s"])
                if a!="go":
                    n=int(r["points"])
                    assert int(r["pre_bytes"])==148+20*n
                    extra=0 if a=="vector"else 18476
                    assert int(r["size"])==int(r["pre_bytes"])+49+(3 if a=="lean"else 9)*n+extra
                    assert (float(r["context_s"])>0.)==(extra>0)
                else:
                    assert r["pre_bytes"]==r["size"]and r["active"]=="0"
            rec=values[a,j]
            rec.update(position=seq.index(a),foreign=int(rec["foreign"]),unknown=int(rec["unknown"]),
                       other=(int(items[0]["group_usage_usec"])/1.e6-rec["cpu_s"])/rec["process_s"],
                       additional_s=sum(float(r["extra_s"])for r in items),samples=int(items[0]["samples"]),
                       observed_s=sum(float(r["context_s"])for r in items))
    return values,scores


def extended(values,scores):
    measurements=(*original.QUALITY,"r3","r7")
    def get(s,a,n,k):
        y=scores[s,a+"_"+n]
        return float(y[k])if k in original.QUALITY else 100.*int(y[k+"_hit"])/int(y[k+"_n"])
    for a in ARMS:
        for s in ("all",*TUM):
            for label,ids in (("all",RUNS),("clear",[n for n in RUNS if original.screened(values,ARMS,n)])):
                if not ids:
                    continue
                pt=[(t,n)for t in (TUM if s=="all"else (s,))for n in ids]
                obs=dict(arm=a,scene=s,group=label,reps=len(ids))
                for k in measurements:
                    obs[k]=mean(get(t,a,n,k)for t,n in pt)
                    for b in ("go","context","vector"):
                        obs[k+"_vs_"+b]=mean(get(t,a,n,k)-get(t,b,n,k)for t,n in pt)
                yield obs


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    mode=parser.parse_args()
    with patch.object(original,"ARMS",ARMS):
        values=verify()
        for tag,fn in (("pairs",original.pairs),("summary",original.summary),
                       ("profiles",original.profiles),("structure",extended)):
            output("context_"+tag,fn(*values),mode.check)
