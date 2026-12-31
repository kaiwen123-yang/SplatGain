"""Use the same scene, repetition and process on both sides of a joint threshold check."""
import argparse
from unittest.mock import patch
from experiments.v9_check import emit
from experiments.v8_color_clock_check import screened,accepted,QUALITY,LOWER,TUM,RUNS
from experiments import v8_prefetch_clock_check as initial,v9_clock_check as later


def joint():
    for phase,program in (("v8",initial),("v9",later)):
        with patch.object(program.source,"ARMS",program.ARMS):
            times,scores=program.verify()
        for arm in program.ARMS[1:]:
            for rep in RUNS:
                a,b=times["go",rep],times[arm,rep]
                clear=screened(times,(arm,"go"),rep)
                quality=[list(accepted(scores,s,arm,"go",rep))for s in TUM]
                segment_pass=sum(all(z)for z in quality)
                by_mean=[(b[k]<=a[k]if k in LOWER else b[k]>=a[k])for k in QUALITY]
                speed=a["process_s"]/b["process_s"]
                gpu=b["peak_mib"]<=a["peak_mib"]
                host=b["host_bytes"]<=a["host_bytes"]
                bytes_ok=b["field_bytes"]<=a["field_bytes"]
                quality_all=segment_pass==len(TUM)
                adequate=speed>=10. and gpu and host and bytes_ok
                yield dict(phase=phase,method=arm,rep=rep,clear=int(clear),speed=speed,
                     gpu_delta_mib=b["peak_mib"]-a["peak_mib"],host_delta_mib=(b["host_bytes"]-a["host_bytes"])/2**20,
                     size_delta=b["field_bytes"]-a["field_bytes"],ten=int(speed>=10.),gpu=int(gpu),host=int(host),
                     storage=int(bytes_ok),budget=int(adequate),mean_pass=int(all(by_mean)),scenes=segment_pass,
                     every=int(quality_all),together_mean=int(adequate and all(by_mean)),together_every=int(adequate and quality_all))


def summary(rows):
    for phase,program in (("v8",initial),("v9",later)):
        for arm in program.ARMS[1:]:
            for name in ("all","paired"):
                q=[r for r in rows if r["phase"]==phase and r["method"]==arm and (name=="all"or r["clear"])]
                if q:
                    yield dict(phase=phase,method=arm,scope=name,pairs=len(q),scene_runs=4*len(q),
                           **{k:sum(v[k]for v in q)for k in ("ten","gpu","host","storage","budget","mean_pass",
                                                             "scenes","every","together_mean","together_every")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    rows=list(joint())
    assert len(rows)==80
    emit("joint_budget",iter(rows),a.check)
    emit("joint_summary",summary(rows),a.check)
