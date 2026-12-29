"""Pair each complete process with its own map scores. Repetition is at process level."""
import argparse
from statistics import median,mean
from experiments.v7_results import PUBLIC,read
from experiments.v7_meter_check import clock
from experiments.v7_live_clock_check import check
from experiments.v7_lineage_check import publish

KEYS=("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")


def audit(d):
    clock(d,None)
    check(d,None)
    records=[]
    summaries=[]
    for family,authority,filename in (("I","live_time","live_quality"),("B","session_time","session_maps")):
        times=read(d/(authority+".csv"))
        values=read(d/(filename+".csv"))
        maps={(x["scene"],x["arm"]):x for x in values}
        runs={}
        for r in times:
            mode=r.get("mode","bulk")
            s=r["scene"]
            k=r["arm"]
            rep=r["rep"]
            scope=s if mode=="solo"else "all"
            name=(mode+"_"if family=="B"else "")+k+"_"+rep
            item=maps[s,name]
            assert r["map_id"]==item["field"]
            runs.setdefault((mode,scope,rep,k),[]).append((r,item))
        for (mode,scope,rep,k),items in runs.items():
            if k=="go":
                continue
            controls=runs[mode,scope,rep,"go"]
            assert len(items)==len(controls)==(1 if mode=="solo"else 4)
            for (t,p),(ref,u)in zip(items,controls,strict=True):
                assert all(t[z]==ref[z]for z in ("scene","sensor","camera","writes"))
                assert all(p[z]==u[z]for z in ("valid","views","queries"))
            t=items[0][0]
            ref=controls[0][0]
            ok=all(t[v]==ref[v]=="0"for v in ("foreign","unknown"))
            speed=float(ref["process_s"])/float(t["process_s"])
            def difference(field):
                return mean(float(y[field])-float(v[field])for (_,y),(_,v)in zip(items,controls,strict=True))
            records.append(dict(family=family,mode=mode,rep=rep,unit=scope,arm=k,quiet=int(ok),
                  writes=sum(int(v["writes"])for v,r in items),views=sum(int(r["views"])for v,r in items),
                  speed=speed,seconds=t["process_s"],go_seconds=ref["process_s"],
                  peak_mib=t["peak_mib"],go_mib=ref["peak_mib"],cpu_s=t["cpu_s"],go_cpu_s=ref["cpu_s"],
                  **{key:difference(key)for key in KEYS}))
    assert len(records)==36
    for family,mode,arm in dict.fromkeys((q["family"],q["mode"],q["arm"])for q in records):
        data=[t for t in records if t["arm"]==arm and t["mode"]==mode and t["family"]==family]
        for clean in (0,1):
            active=[x for x in data if x["quiet"]>=clean]
            if not active:
                continue
            summary=dict(family=family,mode=mode,arm=arm,quiet_only=clean,n=len(active),
               ten=sum(t["speed"]>=10. for t in active),middle=median(t["speed"]for t in active),
               pooled=sum(float(t["go_seconds"])for t in active)/sum(float(t["seconds"])for t in active),
               min_speed=min(t["speed"]for t in active),max_speed=max(t["speed"]for t in active),
               peak_mib=max(float(t["peak_mib"])for t in active),go_mib=max(float(t["go_mib"])for t in active),
               **{key:mean(t[key]for t in active)for key in KEYS})
            summaries.append(summary)
            if clean:
                print(family,mode,arm,len(active),*[round(summary[k],5)for k in ("middle","pooled","peak_mib","go_mib",*KEYS)])
    return records,summaries


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    opt=cli.parse_args()
    for k,items in zip(("session_pairs","session_contrasts"),audit(PUBLIC),strict=True):
        publish(PUBLIC/f"{k}.csv",items,opt.write)
