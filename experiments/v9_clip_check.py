"""Check two orders of single-recording cold starts and report their actual scene results."""
import argparse
from itertools import product
from statistics import mean,median
from experiments.v9_check import HERE,table,index,emit
from experiments.v8_cost_check import TUM
from experiments.v9_measure_check import check_scores,value,LOWER

ARMS=("go","profile","original")
REPS=("0","1")
KEYS=("ok10","ok2","miss","close","distant","psnr","ssim","lpips")
READS=("expected","band_ray")


def verify(name="clip"):
    assert name in ("clip","shared_clip")
    rows=table(HERE/(name+".csv"))
    clocks=index(rows,"scene arm rep",[TUM,ARMS,REPS])
    scores=index(table(HERE/(name+"_read.csv")),"scene arm rep reader",[TUM,ARMS,REPS,READS])
    batches=index(table(HERE/"clock.csv"),"scene arm rep")if name=="clip"else None
    predecessor=index(table(HERE.parent/"v7/stream_serial.csv"),"scene")
    expected=[(s,k)for i,s in enumerate(TUM)for k in (ARMS if i%2==0 else ARMS[::-1])]
    assert [(r["scene"],r["arm"])for r in rows]==expected+expected[::-1]
    for (s,a,j),v in clocks.items():
        original=batches[s,a,"0"]if batches is not None else predecessor[s,]
        assert int(v["position"])==(expected if j=="0"else expected[::-1]).index((s,a))
        assert int(v["writes"])==int(original["writes"])
        assert v["camera"]==original["camera"] and v["sensor"]==predecessor[s,]["sensor"]
        if name=="clip":
            assert v["adjusted_camera"]==original["adjusted_camera"]
        else:
            assert v["adjusted_camera"]==clocks[s,a,"0"]["adjusted_camera"]
            assert (v["camera"]!=v["adjusted_camera"])==(a=="profile")
            assert all(0<=float(v[k])<=98304 for k in ("dispatcher_mib","start_other_mib","peak_other_mib"))
            assert max(int(v[k])for k in ("unknown","foreign"))<=int(v["samples"])
        assert len(v["map_id"])==len(v["sensor"])==64 and v["sensor"]==clocks[s,"go","0"]["sensor"]
        assert 0.<=float(v["motion_s"])<float(v["process_s"])
        assert (float(v["motion_s"])>0.)==(a=="profile")
        assert min(float(v[k])for k in ("gpu_j","cpu_s","peak_mib","samples","host_bytes","size","points"))>0.
        if a!="go":
            assert int(v["size"])==197+29*int(v["points"])+18476
    for (s,a,j,m),q in scores.items():
        # The first bank in v9_clip.grade is always profile.
        fields=lambda r:{k:v for k,v in r.items()if k!="rep"}
        check_scores(fields(q),fields(scores[s,a,j,"expected"]),fields(scores[s,"profile",j,m]))
    print("completed",len(clocks),"processes",len(scores),"readouts")
    return clocks,scores


def matched(clocks,a,s,j):
    return not any(int(clocks[s,b,j][k])for b,k in product((a,"go"),("foreign","unknown")))


def tests(x,y):
    return [value(x,k)<=value(y,k)if k in LOWER else value(x,k)>=value(y,k)for k in KEYS]


def individual(raw,scores):
    for s,j,a in product(TUM,REPS,ARMS[1:]):
        b,t=raw[s,"go",j],raw[s,a,j]
        ratio=float(b["process_s"])/float(t["process_s"])
        for m in READS:
            x,y=scores[s,a,j,m],scores[s,"go",j,m]
            ok=tests(x,y)
            yield dict(scene=s,rep=j,arm=a,reader=m,clear=int(matched(raw,a,s,j)),
                     go_s=b["process_s"],our_s=t["process_s"],speed=ratio,over10=int(ratio>=10.),
                     all_pass=int(all(ok)),successes=sum(ok),gpu_delta=float(t["peak_mib"])-float(b["peak_mib"]),
                     **{k:value(x,k)-value(y,k)for k in (*KEYS,"r3","r7")})


def summary(raw,scores,shared=False):
    for a in ARMS[1:]:
        for scope in (("shared",)if shared else ("all","clear")):
            for site in ("all",*TUM):
                group=[(s,j)for s,j in product(TUM if site=="all"else (site,),REPS)
                        if scope!="clear"or matched(raw,a,s,j)]
                if not group:
                    continue
                def totals(k):
                    return sum(float(raw[s,k,j]["process_s"])for s,j in group)
                for k,m in product(("go",a),READS):
                    runs=[raw[s,k,j]for s,j in group]
                    q=[scores[s,k,j,m]for s,j in group]
                    speed=[float(raw[s,"go",j]["process_s"])/float(raw[s,k,j]["process_s"])for s,j in group]
                    hits=[all(tests(scores[s,k,j,m],scores[s,"go",j,m]))for s,j in group]
                    yield dict(target=a,group=scope,site=site,arm=k,reader=m,pairs=len(group),sites=len({s for s,j in group}),
                       seconds=totals(k),speed=totals("go")/totals(k),median_ratio=median(speed),low=min(speed),high=max(speed),
                       over10=sum(x>=10. for x in speed),passes=sum(hits),
                       joint=sum(x>=10. and p for x,p in zip(speed,hits,strict=True)),
                       peak_mib=max(float(v["peak_mib"])for v in runs),
                       host_mib=max(float(v["host_bytes"])for v in runs)/2**20,
                       cpu_s=sum(float(v["cpu_s"])for v in runs),gpu_j=sum(float(v["gpu_j"])for v in runs),
                       **{name:mean(value(row,name)for row in q)for name in (*KEYS,"r3","r7")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--shared",action="store_true")
    a=p.parse_args()
    name="shared_clip"if a.shared else"clip"
    clocks,metrics=verify(name)
    emit(name+"_pairs",individual(clocks,metrics),a.check)
    emit(name+"_summary",summary(clocks,metrics,a.shared),a.check)
