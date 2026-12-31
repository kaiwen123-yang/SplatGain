"""Recalculate complete cost pairs, quality counts and uneven concurrent CPU demand from the timing ledger."""
import argparse
from itertools import product
from statistics import mean,median

from experiments.v8_check import HERE,table,index
from experiments.v8_cost_check import load,QUALITY,LOWER,TUM
from experiments.v8_joint_check import output

ARMS=("go","vector","odds","flat","luma")
RUNS=tuple(map(str,range(8)))
CODES={"flat":0,"luma":3,"vector":9}
ORDERS=(ARMS,("odds","luma","vector","go","flat"),("flat","go","vector","luma","odds"),
        ("luma","flat","odds","vector","go"))


def verify():
    clocks,scores,detail=load("color_clock",ARMS,RUNS)
    assert len(clocks)==160 and len(scores)==168 and len(detail)==40
    records=table(HERE/"color_clock.csv")
    order=list(dict.fromkeys((r["rep"],r["arm"])for r in records))
    assert len(order)==40
    values={(r["arm"],r["rep"]):r for r in detail}
    for i,j in enumerate(RUNS):
        expected=ORDERS[i%4] if i<4 else ORDERS[i%4][::-1]
        assert order[5*i:5*i+5]==[(j,k)for k in expected]
        for a in ARMS:
            data=[clocks[s,a,j]for s in TUM]
            assert [x["scene"]for x in sorted(data,key=lambda x:int(x["position"]))]==list(TUM[i%4:]+TUM[:i%4])
            extra=0.
            for v in data:
                assert int(v["width"])==160 and int(v["samples"])>0
                assert 0<=int(v["active"])<=int(v["points"])
                assert float(v["new_s"])<=float(v["extra_s"])<=float(v["mapping_s"])
                if a in CODES:
                    assert int(v["pre_bytes"])==148+20*int(v["points"])
                    assert int(v["size"])==int(v["pre_bytes"])+49+CODES[a]*int(v["points"])
                else:
                    assert v["pre_bytes"]==v["size"]
                if a not in ("vector","luma"):
                    assert v["active"]=="0"
                extra+=float(v["extra_s"])
            row=values[a,j]
            row.update(position=expected.index(a),foreign=int(row["foreign"]),unknown=int(row["unknown"]),
                       other=(int(data[0]["group_usage_usec"])/1.e6-row["cpu_s"])/row["process_s"],
                       additional_s=extra,samples=int(data[0]["samples"]))
            assert row["position"]<5 and row["cpu_s"]>0
    return values,scores


def screened(values,arms,r):
    return all(values[a,r]["foreign"]==values[a,r]["unknown"]==0 for a in arms)


def accepted(scores,s,a,b,j):
    for f in QUALITY:
        d=float(scores[s,a+"_"+j][f])-float(scores[s,b+"_"+j][f])
        yield d<=0. if f in LOWER else d>=0.


def pairs(values,scores):
    for j,a in product(RUNS,ARMS):
        one=values[a,j]
        go=values["go",j]
        yield dict(**one,paired=int(screened(values,("go",a),j)),complete=int(screened(values,ARMS,j)),
                   speed=go["process_s"]/one["process_s"],passed=sum(all(accepted(scores,s,a,"go",j))for s in TUM))


def summary(values,scores):
    for a in ARMS[1:]:
        for label,runs in (("all",RUNS),("paired",[j for j in RUNS if screened(values,(a,"go"),j)]),
                           ("complete",[j for j in RUNS if screened(values,ARMS,j)])):
            if not runs:
                continue
            for b in ("go",a):
                lines=[values[b,j]for j in runs]
                def stats(k,fn=median):
                    return fn(v[k] for v in lines)
                speeds=[values["go",j]["process_s"]/values[b,j]["process_s"]for j in runs]
                tests=[list(accepted(scores,s,b,"go",j))for j,s in product(runs,TUM)]
                yield dict(target=a,group=label,arm=b,pairs=len(runs),seconds=stats("process_s"),
                        speed=median(values["go",j]["process_s"]for j in runs)/stats("process_s"),
                        median_ratio=median(speeds),min_ratio=min(speeds),max_ratio=max(speeds),
                        over10=sum(x>=10. for x in speeds),mib=stats("peak_mib",max),
                        host_mib=stats("host_bytes",max)/2**20,cpu_s=stats("cpu_s"),
                        gpu_j=stats("gpu_j")if all(q["gpu_j"]is not None for q in lines)else "",
                        other_min=stats("other",min),other_max=stats("other",max),
                        bytes=stats("field_bytes"),additional_s=stats("additional_s"),all_pass=sum(all(x)for x in tests),
                        **{k:stats(k,mean)for k in QUALITY},
                        **{k+"_passes":sum(x[i] for x in tests)for i,k in enumerate(QUALITY)})


def profiles(values,scores):
    for a in ARMS[1:]:
        for tag in ("all","paired"):
            reps=[r for r in RUNS if tag=="all"or screened(values,("go",a),r)]
            if not reps:
                continue
            for s in TUM:
                tests=[list(accepted(scores,s,a,"go",i))for i in reps]
                def delta(k):
                    return mean(float(scores[s,a+"_"+j][k])-float(scores[s,"go_"+j][k])for j in reps)
                yield dict(group=tag,arm=a,scene=s,pairs=len(reps),all_pass=sum(all(t)for t in tests),
                      **{k:delta(k)for k in QUALITY},
                      **{k+"_passes":sum(t[i]for t in tests)for i,k in enumerate(QUALITY)})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    v=verify()
    output("color_pairs",pairs(*v),opts.check)
    output("color_summary",summary(*v),opts.check)
    output("color_profiles",profiles(*v),opts.check)
