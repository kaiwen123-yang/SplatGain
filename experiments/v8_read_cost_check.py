"""Calculate playback latency from individual completions, using matched uncontended process pairs."""
import argparse
from itertools import product
from math import ceil,isfinite
from statistics import median
from experiments.v8_check import HERE,index,table
from experiments.v8_color_clock_check import TUM,ARMS,RUNS
from experiments.v8_joint_check import output

PHASES=("first","repeat")


def verify():
    loads=index(table(HERE/"read_process.csv"),"scene arm rep",[TUM,ARMS,RUNS])
    replay=index(table(HERE/"read_verified.csv"),"scene arm rep",[TUM,ARMS,RUNS])
    reference=index(table(HERE/"color_clock_score.csv"),"scene arm")
    calls=index(table(HERE/"read_calls.csv"),"scene arm rep phase index")
    assert len(calls)==6480
    groups={}
    for a,r in product(ARMS,RUNS):
        rows=[loads[s,a,r] for s in TUM]
        assert sum(int(v["views"])for v in rows)==81
        for k in ("process_s","peak_mib","foreign","unknown","samples","cpu_s","host_bytes"):
            assert len({x[k]for x in rows})==1
        first=min(rows,key=lambda v:int(v["position"]))
        assert float(first["peak_mib"])>0. and float(first["process_s"])>0.
        groups[a,r]=dict(first,load_total=sum(float(q["read_s"])for q in rows))
        for phase in PHASES:
            ns=[]
            for s in TUM:
                obs=replay[s,a,r]
                ref=reference[s,a+"_"+r]
                assert ref["views"]==obs["views"]==loads[s,a,r]["views"] and obs["identical"]=="1"
                assert obs["valid"]==ref["valid"]
                assert all(int(obs[k])-int(ref[k])==int(obs[k+"_difference"])for k in ("sse","ok2","ok10"))
                ns.extend(int(calls[s,a,r,phase,str(i)]["ns"])for i in range(int(ref["views"])))
            assert len(ns)==81 and min(ns)>0
            groups[a,r][phase]=[v/1.e6 for v in ns]
        assert sum(sum(groups[a,r][p]) for p in PHASES)<1000.*float(first["process_s"])
    return groups


def percentile(data,p):
    return sorted(data)[max(0,ceil(p*len(data))-1)]


def summary(groups):
    for candidate in ARMS[1:]:
        paired=[r for r in RUNS if not any(int(groups[a,r][k])for a in ("go",candidate)for k in ("foreign","unknown"))]
        for tag,reps in (("all",RUNS),("paired",paired)):
            for a in ("go",candidate):
                if not reps:
                    continue
                data=[groups[a,r]for r in reps]
                def med(k):
                    return median([float(v[k])for v in data])
                out=dict(target=candidate,arm=a,group=tag,pairs=len(reps),process_s=med("process_s"),
                         cpu_s=med("cpu_s"),peak_mib=max(float(v["peak_mib"])for v in data),
                         host_mib=max(int(v["host_bytes"])for v in data)/2**20,
                         after_init_ms=med("first_delivered")*1000.,load_ms=med("load_total")*1000.)
                for p in PHASES:
                    x=[q for v in data for q in v[p]]
                    assert all(isfinite(q)and q>0. for q in x)
                    out.update({p+"_median_ms":median(x),p+"_p95_ms":percentile(x,.95),
                                p+"_max_ms":max(x),p+"_total_ms":median(sum(v[p])for v in data)})
                yield out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    output("read_summary",summary(verify()),opts.check)
