"""Independent cold starts from the same raw RGB-D. Serialize with all other native clocks."""
import os
import sys
import fcntl
import json
from pathlib import Path
from experiments import v7_cycle as external

ROOT=external.ROOT
TUM=external.TUM
HOME=ROOT/"k_cold"
TAGS=("go","joint6","joint4")


def schedule():
    for j in range(3):
        for i in range(4):
            s=TUM[(i+j)%4]
            k=(i+j)%3
            for a in TAGS[k:]+TAGS[:k]:
                yield j,s,a


def output(j,s,a):
    folder=HOME/str(j)/a/s
    return external.artifact(folder,"go")if a=="go"else folder/"field.sg16"


def trial(card,nv,j,s,a,index):
    from experiments.v7_service_clock import profile
    from experiments.v7_k_stream import verify,command
    from experiments.v4_queue import atomic,sha
    root=HOME/str(j)/a
    root.mkdir(parents=True,exist_ok=True)
    folder=root/s
    stamp=root/(s+".json")
    if stamp.exists():
        prior=json.loads(stamp.read_text())
        assert prior["field"]==sha(output(j,s,a))and prior["sequence"]==index
        return prior
    if a=="go":
        cmd=[sys.executable,"-B","-m","experiments.v7_k_meter","go",str(j),s]
    else:
        cmd=command(s,a,folder)
    measure=profile(cmd,root/(s+".log"),nv,card)
    if a=="go":
        report=json.loads((root/(s+"_times.json")).read_text())
        info=external.review(folder,"go",s)
        values=dict(tracker_s=report["track_s"],finish_s=report["ready_s"],updater_s=report["map_s"],
           layers=0,network="none",start="none",engine_s=info["inner_s"],writes=info["writes"],
           camera=info["camera"],sensor=info["sensor"],points=info["points"])
    else:
        raw=verify(s,a,folder)
        values=dict(tracker_s=raw["track_s"],finish_s=raw["all_s"],updater_s=raw["initial_s"]+raw["update_s"]+raw["save_s"],
            layers=raw["steps"],network=raw["model"],start=raw["initial"],engine_s=raw["update_s"],
            writes=raw["writes"],camera=raw["camera"],sensor=raw["sensor"],points=raw["final"])
    p=output(j,s,a)
    record=dict(scene=s,rep=j,arm=a,sequence=index,width=160,**values,**measure,
                bytes=p.stat().st_size,field=sha(p),registration=sha(folder/"tracker/registration.csv"))
    atomic(stamp,record)
    print(index,s,j,a,record["process_s"],record["peak_mib"],record["foreign"],record["unknown"],flush=True)
    return record


def measure():
    import pynvml as nv
    from experiments.v4_queue import sha
    from experiments.v3x_clock import BINARY
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v4_controls import save
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(external.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    nv.nvmlInit()
    device=nv.nvmlDeviceGetHandleByIndex(0)
    values=[trial(device,nv,j,s,a,i)for i,(j,s,a)in enumerate(schedule())]
    nv.nvmlShutdown()
    save("k_cold",values)


def score(s):
    from experiments.v4_queue import sha
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    from experiments.v4_read import evaluate
    rows=read(ROOT/"results/k_cold.csv")
    maps=[]
    for r in rows:
        if r["scene"]==s:
            p=output(int(r["rep"]),s,r["arm"])
            assert sha(p)==r["field"]
            maps.append((r["arm"]+"_"+r["rep"],p,r["field"]))
    assert len(maps)==9
    save("k_cold_score_"+s,evaluate(s,maps,HOME/"views"/s,"symmetric"))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        if sys.argv[1]=="go":
            import time
            j=int(sys.argv[2])
            s=sys.argv[3]
            assert s in TUM and j in range(3)
            parent=HOME/str(j)/"go"
            d=parent/s
            start=time.monotonic()
            elapsed=external.front(d,s,True)
            mid=time.monotonic()
            external.go(s,d,d/"tracker/mav0")
            end=time.monotonic()
            (parent/(s+"_times.json")).write_text(json.dumps(dict(track_s=elapsed,map_s=end-mid,ready_s=end-start)))
        elif sys.argv[1]=="clock":
            with (ROOT/"log/meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                measure()
        else:
            assert sys.argv[1]in TUM
            score(sys.argv[1])
    else:
        from experiments.v5_summary import verify_group
        from experiments.v4_queue import run
        from experiments.v4_controls import save
        from experiments.v4_sources import read
        verify_group(ROOT,"k_system",28)
        tasks={"measure":(set(),"v7_k_meter",["clock"],["results/k_cold.csv"])}
        tasks.update({s:({"measure"},"v7_k_meter",[s],[f"results/k_cold_score_{s}.csv"])for s in TUM})
        run("k_cold",tasks,3)
        save("k_cold_scores",[t for s in TUM for t in read(ROOT/f"results/k_cold_score_{s}.csv")])
