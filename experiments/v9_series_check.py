"""Compare non-overlapping and pipelined programs in the same two ordered experiments."""
import argparse
from statistics import mean,median
from itertools import product
from experiments.v9_check import HERE,table,index,emit
from experiments.v9_clip_check import TUM,REPS,READS,KEYS,value,check_scores,tests

ARMS=("go","profile","original","ahead")


def verify():
    timing=table(HERE/"series.csv")
    clocks=index(timing,"scene arm rep",[TUM,ARMS,REPS])
    data=index(table(HERE/"series_read.csv"),"scene arm rep reader",[TUM,ARMS,REPS,READS])
    ref=index(table(HERE/"shared_clip.csv"),"scene arm rep")
    seen=[(v["arm"],v["scene"])for v in timing]
    order=list(product(ARMS,TUM))
    assert seen==order+order[::-1]
    for j,k in product(REPS,ARMS):
        rows=[clocks[s,k,j]for s in TUM]
        for x in ("samples","foreign","unknown","dispatcher_mib","start_other_mib","peak_other_mib",
                  "process_s","peak_mib","host_bytes","gpu_j","cpu_s"):
            assert len({r[x]for r in rows})==1
        assert sum(int(r["writes"])for r in rows)==418
        assert int(rows[0]["samples"])>0 and float(rows[0]["process_s"])>0.
        for v in rows:
            orig=ref[v["scene"],"profile"if k=="ahead"else k,j]
            assert int(v["barrier"])==int(k!="ahead")
            assert all(orig[x]==v[x]for x in ("camera","adjusted_camera","writes"))
            assert int(v["lookahead"])==int(k=="ahead")
            if k!="go":
                assert int(v["size"])==197+29*int(v["points"])+18476
    for (s,k,j,m),v in data.items():
        check_scores(v,data[s,k,j,"expected"],data[s,"profile",j,m])
    print("recordings",len(clocks),"readouts",len(data),"processes",len(ARMS)*len(REPS))
    return clocks,data


def summary(clocks,data):
    cold=index(table(HERE/"shared_clip.csv"),"scene arm rep")
    for k,m in product(ARMS,READS):
        for group in (*REPS,"all"):
            rounds=REPS if group=="all"else(group,)
            times=[clocks[TUM[0],k,j]for j in rounds]
            reference=[clocks[TUM[0],"go",j]for j in rounds]
            pairs=[(s,j)for s,j in product(TUM,rounds)]
            records=[data[s,k,j,m]for s,j in pairs]
            ratios=[float(b["process_s"])/float(a["process_s"])for a,b in zip(times,reference,strict=True)]
            seconds=sum(float(v["process_s"])for v in times)
            separate=sum(float(cold[s,k,j]["process_s"])for s,j in pairs)if k in ("go","profile","original")else None
            yield dict(arm=k,reader=m,group=group,batches=len(rounds),seconds=seconds,
                ratio=sum(float(r["process_s"])for r in reference)/seconds,
                median_ratio=median(ratios),over10=sum(t>=10 for t in ratios),
                earlier_cold=separate if separate else "",cold_over_series=separate/seconds if separate else "",
                passes=sum(all(tests(data[s,k,j,m],data[s,"go",j,m]))for s,j in pairs),
                **{x:sum(int(v[x])for v in times)for x in ("samples","foreign","unknown")},
                **{x:max(float(v[x])for v in times)for x in ("peak_mib","dispatcher_mib","peak_other_mib")},
                **{x:mean(value(r,x)for r in records)for x in (*KEYS,"r3","r7")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    emit("series_summary",summary(*verify()),a.check)
