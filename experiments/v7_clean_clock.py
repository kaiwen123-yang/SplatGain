"""All K cold pairs, quiet pairs, per-scene and leave-one-scene statistics. No replacement or trimming."""
import argparse
from statistics import median,mean
from experiments.v7_k_meter_check import cold,TUM,read,PUBLIC,METRICS
from experiments.v7_lineage_check import publish


def audit(d):
    cold(d,None)
    times=read(d/"k_cold.csv")
    results=read(d/"k_cold_scores.csv")
    index={(q["scene"],int(q["rep"]),q["arm"]):q for q in times}
    values={(q["scene"],q["arm"]):q for q in results}
    pairs=[]
    panels=[]
    for arm in ("joint6","joint4"):
        group=[]
        for s in TUM:
            for j in range(3):
                x,y=(index[s,j,k]for k in ("go",arm))
                before,after=(values[s,k+"_"+str(j)]for k in ("go",arm))
                assert before["field"]==x["field"]and after["field"]==y["field"]
                free=all(t[k]=="0"for t in (x,y)for k in ("foreign","unknown"))
                a,b=float(x["process_s"]),float(y["process_s"])
                assert all(x[k]==y[k]for k in ("writes","camera","sensor","registration"))
                group.append(dict(scene=s,rep=j,arm=arm,quiet=int(free),go_s=a,system_s=b,speed=a/b,
                    go_mib=float(x["peak_mib"]),system_mib=float(y["peak_mib"]),
                    **{k:float(after[k])-float(before[k])for k in METRICS}))
        pairs.extend(group)
        for quiet in (0,1):
            for drop in ("none",*TUM):
                scenes=[s for s in TUM if s!=drop]
                rows=[r for r in group if r["scene"]in scenes and r["quiet"]>=quiet]
                def typical(k):
                    return sum(median(r[k]for r in rows if r["scene"]==s)for s in scenes)
                def rate(k):
                    return mean(mean(r[k]for r in rows if r["scene"]==s)for s in scenes)
                panels.append(dict(arm=arm,quiet_only=quiet,omit=drop,pairs=len(rows),
                    ten=sum(r["speed"]>=10. for r in rows),median=median(r["speed"]for r in rows),
                    sum_medians=typical("go_s")/typical("system_s"),
                    max_go=max(r["go_mib"]for r in rows),max_system=max(r["system_mib"]for r in rows),
                    **{k:rate(k)for k in METRICS}))
    return pairs,panels


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    for name,rows in zip(("k_pairs","k_sensitivity"),audit(PUBLIC),strict=True):
        publish(PUBLIC/(name+".csv"),rows,opt.write)
        print(name,len(rows))
