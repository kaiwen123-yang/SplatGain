"""Fresh process for one recording, including all imports, map creation and exit."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from experiments import v9_clock as batch,v7_cycle as external
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v4_queue import ROOT,sha,run,atomic
from experiments.v8_deployment import monitor

DEST=ROOT/"v9/solo"
ARMS=("go","profile","original")
REPEATS=(0,1)


def order(j):
    tasks=[]
    scenes=TUM if not j else TUM[::-1]
    for s in scenes:
        i=TUM.index(s)
        a=ARMS if i%2==0 else ("original","profile","go")
        if j:
            a=a[::-1]
        tasks.extend((s,k)for k in a)
    return tasks


def directory(s,k,j):
    return DEST/s/str(j)/k


def map_path(s,k,j):
    folder=directory(s,k,j)
    return external.artifact(folder/s,"go")if k=="go"else folder/"0000/field.bin"


def command(s,k,j):
    assert s in TUM and j in REPEATS and k in ARMS
    if k=="go":
        return [sys.executable,"-B","-m","experiments.v9_clip","external",s,str(j)]
    with batch.configured(DEST/s):
        cmd=batch.request(j,k,(s,))
    assert cmd[cmd.index("--destination")+1]==directory(s,k,j)
    assert "--prefetch"not in cmd and cmd.count("--input")==1
    return cmd


def verify(s,k,j):
    from experiments.v8_native import NATIVE,verify as binaries
    from splatgain.v8_radiance import unpack
    from splatgain.v8_context import split
    from splatgain.v7_stream import checked_stream
    folder=directory(s,k,j)
    path=map_path(s,k,j)
    base,=[r for r in read(batch.raw.V7/"results/stream_serial.csv")if r["scene"]==s]
    info=dict(scene=s,arm=k,rep=j,size=path.stat().st_size,map_id=sha(path),camera=base["camera"],
              sensor=base["sensor"],writes=int(base["writes"]),adjusted_camera=base["camera"],motion_s=0.)
    if k=="go":
        v=external.review(folder/s,"go",s)
        items=json.loads((folder/"time.json").read_text())
        assert len(items)==1 and items[0]["scene"]==s
        assert all(info[x]==v[x]for x in ("map_id","size","camera","sensor","writes"))
        info.update(points=int(v["points"]),track_s=items[0]["track_s"])
    else:
        binaries()
        data=folder/"0000"
        report=json.loads((folder/"session.json").read_text())
        row,=report["records"]
        assert not report["prefetch"]and report["sparse"]and report["strength"]==1.
        assert report["model"]==sha(ROOT/"residual_fit/odds/11/model.pt")
        assert report["direction"]==sha(batch.parent.old.LIB)and report["support_module"]==sha(batch.parent.LIB)
        assert report["tracker"]==sha(NATIVE/"track")and report["seed"]==sha(NATIVE/"seed.so")
        assert row==json.loads((data/"result.json").read_text())
        assert row["initial"]==sha(data/"seed.sg16")and row["field"]==info["map_id"]
        src=data/"tracker/mav0"
        assert row["sensor"]==info["sensor"]==checked_stream(src/"coarse.bin",row["writes"])
        assert row["camera"]==info["camera"]==sha(src/"gt_trajectory.csv")
        assert row["registration"]==base["registration"]==sha(data/"tracker/registration.csv")
        assert row["writes"]==row["scheduled"]==info["writes"]and row["max_error"]<=.001
        buf,table=split(path.read_bytes(),"cpu")
        g,_=unpack(buf)
        assert sum(map(len,g))==row["total_new"]+row["total_old"]
        assert len(table)==6144 and 29*sum(map(len,g))+197+18476==info["size"]
        if k=="profile":
            assert report["motion_module"]==sha(batch.LIB)
            batch.validate_adjusted(data,row,k)
            info.update(adjusted_camera=row["adjusted_camera"],motion_s=row["motion_s"])
        info.update(points=sum(map(len,g)),track_s=row["track_s"])
    return info


def collect():
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v3x_clock import BINARY
    import pynvml as nv
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(external.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    DEST.mkdir(parents=True,exist_ok=True)
    entries=[]
    nv.nvmlInit()
    try:
        card=nv.nvmlDeviceGetHandleByIndex(0)
        for j in REPEATS:
            for i,(s,k)in enumerate(order(j)):
                d=directory(s,k,j)
                rec=d/"verified.json"
                if rec.exists():
                    row=json.loads(rec.read_text())
                    check=verify(s,k,j)
                    assert all(row[t]==x for t,x in check.items())and row["position"]==i
                    entries.append(row)
                    continue
                assert not d.exists()
                cmd=command(s,k,j)
                print("admit",j,s,k,flush=True)
                while any(t.pid!=os.getpid()for t in nv.nvmlDeviceGetComputeRunningProcesses(card)):
                    time.sleep(5.)
                start=nv.nvmlDeviceGetTotalEnergyConsumption(card)
                info=monitor(cmd,DEST/f"{j}_{s}_{k}.log",nv,card)
                energy=.001*(nv.nvmlDeviceGetTotalEnergyConsumption(card)-start)
                row=dict(**verify(s,k,j),position=i,**info,gpu_j=energy)
                atomic(rec,row)
                print("checked",j,s,k,info["process_s"],info["foreign"],info["unknown"],flush=True)
                entries.append(row)
    finally:
        nv.nvmlShutdown()
    save("v9_clip",entries)


def grade(s):
    from experiments.v8_store import init
    from experiments.v9_render import load,measure
    from experiments.v5_score import probes
    init()
    out=[]
    for j in REPEATS:
        data={}
        for a in ARMS:
            q=json.loads((directory(s,a,j)/"verified.json").read_text())
            f=map_path(s,a,j)
            assert q["map_id"]==sha(f) and f.stat().st_size==q["size"]
            if a!="go":
                data[a]=f.read_bytes()
        bank=load(data,map_path(s,"go",j))
        out.extend(measure(bank,iter(probes(s)),dict(scene=s,rep=j)))
    save("v9_clip_read_"+s,out)


def queue():
    assert (ROOT/"receipts/v9_clock.exit").read_text().strip()=="0"
    files=["results/v9_clip.csv"]
    known={q["scene"]:int(q["writes"])for q in read(ROOT/"results/v9_clock.csv")}
    for j in REPEATS:
        for s,k in order(j):
            p=directory(s,k,j).relative_to(ROOT).as_posix()
            files.append(p+"/verified.json")
            if k=="go":
                files.append(p+f"/{s}/goRun/gs/merged/iteration_{known[s]}/point_cloud.ply")
            else:
                files.extend([p+"/0000/field.bin",p+"/session.json",p+"/0000/seed.sg16",p+"/0000/result.json"])
    jobs={"time":(set(),"v9_clip",["time"],files)}
    for s in TUM:
        jobs[s]=({"time"},"v9_clip",["grade",s],[f"results/v9_clip_read_{s}.csv"])
    run("v9_clip",jobs,4)
    save("v9_clip_read",[r for s in TUM for r in read(ROOT/f"results/v9_clip_read_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="external":
        _,_,s,j=sys.argv
        assert s in TUM and int(j)in REPEATS
        external.TUM=(s,)
        external.OUT=DEST/s
        external.worker("go",int(j))
    elif sys.argv[1:]==["time"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            collect()
    else:
        _,op,s=sys.argv
        assert op=="grade"and s in TUM
        grade(s)
