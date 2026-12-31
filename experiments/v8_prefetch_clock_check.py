"""Separate the merit of sparse encoding from advancing one independent recording."""
import argparse
from statistics import mean,median
from unittest.mock import patch
from experiments.v8_check import HERE,table
from experiments.v8_cost_check import TUM,load
from experiments.v8_joint_check import output
from experiments import v8_color_clock_check as source

RUNS=source.RUNS
ARMS=("go","ahead","serial","sparse","moderate")
PERM=(ARMS,("moderate","serial","ahead","go","sparse"),
      ("sparse","go","ahead","moderate","serial"),("serial","moderate","sparse","ahead","go"))


def verify():
    clocks,scores,rows=load("prefetch_clock",ARMS,RUNS)
    assert len(clocks)==160 and len(scores)==168 and len(rows)==40
    history=table(HERE/"prefetch_clock.csv")
    order=list(dict.fromkeys((x["rep"],x["arm"])for x in history))
    values={(r["arm"],r["rep"]):r for r in rows}
    for i,j in enumerate(RUNS):
        seq=PERM[i%4]if i<4 else PERM[i%4][::-1]
        assert order[i*5:i*5+5]==[(j,a)for a in seq] and abs(seq.index("go")-seq.index("ahead"))==1
        for a in ARMS:
            r=values[a,j]
            data=[clocks[s,a,j]for s in TUM]
            assert [v["scene"]for v in sorted(data,key=lambda x:int(x["position"]))]==list(TUM[i%4:]+TUM[:i%4])
            for x in data:
                assert int(x["width"])==160 and int(x["samples"])>0
                assert int(x["lookahead"])==int(a in ("ahead","moderate"))
                assert int(x["sparse"])==int(a in ("ahead","moderate","sparse"))
                assert (float(x["mean_before_s"])>0.)==bool(int(x["lookahead"]))
                if a!="go":
                    assert int(x["size"])==int(x["points"])*29+197+18476
                    assert 0<int(x["active"])<=int(x["points"])
                    assert 0.<float(x["new_s"])<=float(x["extra_s"])<=float(x["mapping_s"])
                else:
                    assert x["size"]==x["pre_bytes"]
            r.update(position=seq.index(a),foreign=int(r["foreign"]),unknown=int(r["unknown"]),
                     additional_s=sum(float(x["extra_s"])for x in data),
                     mean_before_s=sum(float(x["mean_before_s"])for x in data),
                     samples=int(data[0]["samples"]),
                     other=(int(data[0]["group_usage_usec"])/1.e6-r["cpu_s"])/r["process_s"])
    return values,scores


def within(values,scores):
    for alternative in ("serial","sparse","moderate"):
        for g,reps in (("all",RUNS),("paired",[j for j in RUNS if source.screened(values,("ahead",alternative),j)])):
            if not reps:
                continue
            times=[values[alternative,j]["process_s"]-values["ahead",j]["process_s"]for j in reps]
            row=dict(reference=alternative,group=g,pairs=len(reps),time_saved=median(times),minimum=min(times),
                     maximum=max(times),faster=sum(v>0 for v in times))
            for k in (*source.QUALITY,"r3_hit","r7_hit"):
                delta=[float(scores[s,"ahead_"+j][k])-float(scores[s,alternative+"_"+j][k])for j in reps for s in TUM]
                row[k]=mean(delta)
                row[k+"_maximum"]=max(map(abs,delta))
            yield row


def stability(values,scores):
    for a in ARMS[1:]:
        for name,screen in (("all",()),("paired",("go",a)),("complete",ARMS)):
            ids=[n for n in RUNS if source.screened(values,screen,n)]
            if len(ids)<2:
                continue
            def ratio(exclude):
                med=lambda x:median(values[x,n]["process_s"] for n in ids if n!=exclude)
                return med("go")/med(a)
            loo=list(map(ratio,ids))
            for variant in ("go",a):
                items=[scores[s,variant+"_"+n]for s in TUM for n in ids]
                yield dict(group=name,target=a,arm=variant,pairs=len(ids),low=min(loo),high=max(loo),
                           r3=mean(100*int(t["r3_hit"])/int(t["r3_n"])for t in items),
                           r7=mean(100*int(t["r7_hit"])/int(t["r7_n"])for t in items))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    with patch.object(source,"ARMS",ARMS):
        v=verify()
        for name,fn in (("pairs",source.pairs),("summary",source.summary),("profiles",source.profiles),
                        ("internal",within),("stability",stability)):
            output("prefetch_"+name,fn(*v),opts.check)
