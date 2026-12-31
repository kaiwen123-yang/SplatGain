"""Charge one startup while explicitly forbidding cross-recording preparation."""
import json
import os
from pathlib import Path
import runpy
import sys
from time import monotonic
from unittest.mock import patch

from experiments import v9_clock as batch,v7_cycle as external
from experiments.v9_shared_clip import profile
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read

DEST=ROOT/"v9/series"
ARMS=("go","profile","original","ahead")
REPS=(0,1)


def rotation(j):
    assert j in REPS
    return (TUM,ARMS)if j==0 else(TUM[::-1],ARMS[::-1])


class Pending:
    """No work, including tracking, is submitted until the preceding map is already on disk."""
    def __init__(self,index,start):
        self.index=index
        self.start=start
        self.task=start(index)if not index else None

    def result(self):
        if self.task is None:
            self.task=self.start(self.index)
        return self.task.result()


def schedule(folders,destination,native,threads,tracker,builder,*motion):
    from splatgain.v8_pipeline import tracked,seed
    from splatgain.v9_pipeline import adjusted_seed
    if motion:
        mode,lib,signature,cpu=motion
        if sha(lib)!=signature or mode!="profile"or cpu!=5:
            raise ValueError("unexpected serial alignment")
    def start(i):
        if i:
            prior=destination/f"{i-1:04d}"
            assert (prior/"result.json").is_file()and (prior/"field.bin").is_file()
        job=tracker.submit(tracked,folders[i],destination/f"{i:04d}",native,threads)
        if not motion:
            return builder.submit(seed,job)
        from splatgain.v9_native_motion import native as kernels
        return builder.submit(adjusted_seed,job,kernels(lib),mode,cpu)
    return [Pending(i,start)for i in range(len(folders))]


def external_serial(j):
    rows=[]
    begin=monotonic()
    root=DEST/str(j)/"go"
    for s in rotation(j)[0]:
        d=root/s
        elapsed=external.front(d,s,True)
        tic=monotonic()
        external.go(s,d,d/"tracker/mav0")
        end=monotonic()
        rows.append(dict(scene=s,track_s=elapsed,prepare_s=0.,map_s=end-tic,ready_s=end-begin))
    (root/"time.json").write_text(json.dumps(rows))


def cmd(j,k):
    if k=="go":
        return [sys.executable,"-B","-m","experiments.v9_series","external",str(j)]
    with batch.configured(DEST):
        params=batch.request(j,k,rotation(j)[0])
    assert params[3]=="splatgain.v8_color_process"
    if k!="ahead":
        assert "--prefetch"not in params
        params[3:4]=["experiments.v9_series","serial"]
    return params


def folder(j,k,s):
    i=rotation(j)[0].index(s)
    return DEST/str(j)/k/(s if k=="go"else f"{i:04d}")


def artifact(j,k,s):
    root=folder(j,k,s)
    return external.artifact(root,"go")if k=="go"else root/"field.bin"


def checked(j,k,info):
    record=dict(info)
    energy=record.pop("gpu_j")
    sequence=rotation(j)[0]
    with batch.configured(DEST):
        rows=batch.inspect(j,k,sequence,record,energy)
    assert len(rows)==4
    last=None
    for s,v in zip(sequence,rows,strict=True):
        d=folder(j,k,s)
        assert v["scene"]==s and v["map_id"]==sha(artifact(j,k,s))
        if last is not None and k!="ahead":
            # front.log is created before the tracker runs and closed after it exits.
            assert last.stat().st_mtime_ns<=(d/"front.log").stat().st_ctime_ns
        last=artifact(j,k,s)if k=="go"else d/"result.json"
        v["barrier"]=int(k!="ahead")
    return rows


def collect():
    from experiments.v3x_clock import BINARY
    from experiments.v3af_clock import PARAMS,CONFIG
    import pynvml as nv
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(external.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    DEST.mkdir(exist_ok=True,parents=True)
    rows=[]
    nv.nvmlInit()
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        for j in REPS:
            for name in rotation(j)[1]:
                path=DEST/str(j)/name
                receipt=path/"verified.json"
                if receipt.exists():
                    result=json.loads(receipt.read_text())
                    assert [v["map_id"]for v in result]==[sha(artifact(j,name,s))for s in rotation(j)[0]]
                else:
                    assert not path.exists()
                    print("start",j,name,flush=True)
                    info=profile(cmd(j,name),DEST/f"{j}_{name}.log",nv,gpu,os.getppid())
                    result=checked(j,name,info)
                    atomic(receipt,result)
                rows.extend(result)
                print("checked",j,name,result[0]["process_s"],result[0]["foreign"],flush=True)
    finally:
        nv.nvmlShutdown()
    save("v9_series",rows)


def grade(s):
    from experiments.v8_store import init
    from experiments.v9_render import load,measure
    from experiments.v5_score import probes
    init()
    rows=[]
    for j in REPS:
        inputs={}
        for k in ARMS:
            v,=[v for v in read(ROOT/"results/v9_series.csv")if v["scene"]==s and v["arm"]==k and int(v["rep"])==j]
            f=artifact(j,k,s)
            assert sha(f)==v["map_id"]and f.stat().st_size==int(v["size"])
            if k!="go":
                inputs[k]=f.read_bytes()
        rows+=measure(load(inputs,artifact(j,"go",s)),iter(probes(s)),dict(scene=s,rep=j))
    save("v9_series_read_"+s,rows)


def queue():
    from experiments.v9_between import interval
    phase=interval()
    if not phase:
        raise ValueError("active time trial")
    if phase=="closed"and (ROOT/"log/v9_clip.out").is_file():
        while not (ROOT/"receipts/v9_clip.exit").is_file():
            import time
            time.sleep(5.)
    assert (ROOT/"receipts/v9_shared_clip.exit").read_text().strip()=="0"
    files=["results/v9_series.csv"]
    n={v["scene"]:v["writes"]for v in read(ROOT/"results/v9_shared_clip.csv")}
    for j in REPS:
        for a in ARMS:
            files.append(f"v9/series/{j}/{a}/verified.json")
            for s in TUM:
                rel=folder(j,a,s).relative_to(ROOT).as_posix()
                if a=="go":
                    files.append(rel+"/goRun/gs/merged/iteration_"+n[s]+"/point_cloud.ply")
                else:
                    files.extend(rel+"/"+k for k in ("field.bin","result.json","seed.sg16"))
    jobs={"time":(set(),"v9_series",["time"],files)}
    for s in TUM:
        jobs[s]=({"time"},"v9_series",["score",s],[f"results/v9_series_read_{s}.csv"])
    run("v9_series",jobs,4)
    save("v9_series_read",[q for s in TUM for q in read(ROOT/f"results/v9_series_read_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="serial":
        from splatgain import v8_pipeline,v9_pipeline
        sys.argv=["splatgain.v8_color_process",*sys.argv[2:]]
        with patch.object(v8_pipeline,"schedule",schedule),patch.object(v9_pipeline,"schedule",schedule):
            runpy.run_module("splatgain.v8_color_process",run_name="__main__",alter_sys=True)
    elif sys.argv[1]=="external":
        external_serial(int(sys.argv[2]))
    elif sys.argv[1:]==["time"]:
        collect()
    else:
        _,op,s=sys.argv
        assert op=="score"and s in TUM
        grade(s)
