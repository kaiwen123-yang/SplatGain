"""Timestamp the complete CPU tracker and GPU revision, including their actual overlap.

A reader may parse the weights before the tracking process succeeds. The writer
never signals readiness on an error. No evaluation camera or old graph is provided.
"""
from contextlib import contextmanager
from pathlib import Path
from threading import Thread,Event
from unittest.mock import patch
import json
import os
import resource
import subprocess as sp
import sys
import time
import psutil

from experiments import v3aw_clock as prior
from experiments import v3ag_clock as bench
from experiments.v3ap_clock import METHODS,PROGRAM,ROOT
from experiments.v3ad_sensor import source_folder,digest,read,publish
from experiments.v3ad_baseline import files

HOME=ROOT/"pipeline"
BINARY=HOME/"native/sgrev"
PINNED="5c1598acf7b498722241692d31ccf4d24fb6574d20f068ca950bd63d713c7132"
# Same network and candidate type throughout, except the denser sampling control.
CONFIG={"old":("au4",False,False,"full"),"serial":("au4",False,False,"full"),
    "overlap":("au4",True,False,"full"),"paged":("au4",True,True,"full"),
    "paged_only":("au4",False,True,"full"),"fine":("au3",True,True,"full"),
    "substitute":("au4",True,True,"replace")}
ORDER=("overlap","go","serial","paged","fine","compact","old","paged_only","substitute")
assert set(ORDER)==set(CONFIG)|{"go","compact"}


def execute(register,cmd,env,d,concurrent,nv,gpu):
    samples=[]
    failed=[]
    children=[]
    end=Event()
    def sample():
        while not end.is_set():
            try:
                pids={p.pid for p in list(children)}
                contexts=nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                own=sum(c.usedGpuMemory for c in contexts if c.pid in pids)
                others=[c.usedGpuMemory for c in contexts if c.pid not in pids]
                rss=0
                for pid in pids:
                    try:
                        rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                samples.append((own,len(others),sum(others),rss))
                end.wait(.01)
            except Exception as e:
                failed.append(e)
                return
    with (d/"front.log").open("xb") as log,(d/"stdout.log").open("xb") as result:
        t0=time.perf_counter()
        front=sp.Popen(register,cwd=d,env=env,stdout=log,stderr=sp.STDOUT)
        children.append(front)
        meter=Thread(target=sample)
        meter.start()
        def start(pipe):
            ts=time.perf_counter()
            p=sp.Popen(cmd,stdin=sp.PIPE if pipe else sp.DEVNULL,cwd=d,stdout=result,stderr=sp.STDOUT)
            children.append(p)
            return p,ts
        back=None
        try:
            if concurrent:
                back,begin=start(True)
            code=front.wait()
            t1=time.perf_counter()
            if code!=0:
                raise RuntimeError("tracking failed before readiness")
            for channel in ("cam0","cam1"):
                (d/"tracker/mav0"/channel).symlink_to("rgb0",target_is_directory=True)
            if not concurrent:
                back,begin=start(False)
            else:
                back.stdin.write(b"RGBD_COMPLETE\n")
                back.stdin.close()
            status=back.wait()
            stop=time.perf_counter()
            if status!=0:
                raise RuntimeError("mapping failed")
        finally:
            if back is not None and back.stdin is not None and not back.stdin.closed:
                back.stdin.close()
            for proc in children:
                proc.wait()
            end.set()
            meter.join()
    if not samples or failed:
        raise RuntimeError("resource meter failed")
    overlap=max(0.,t1-begin)
    return t1-t0,stop-begin,overlap,stop-t0,samples


def program(arm):
    return prior.BINARY if arm=="old" else BINARY


def confirm(arm,metadata,d,ref,original):
    source,concurrent,paged,profile=CONFIG[arm]
    plan=(*prior.PLAN[source][:3],profile,"learned")
    with patch.dict(prior.PLAN,{arm:plan}):
        prior.check_output(arm,metadata,d,ref,original)
    if arm!="old":
        assert metadata["deferred"]==int(concurrent)
        assert metadata["paged"]==int(paged)
        assert metadata["wait_s"]>=0. and (concurrent or metadata["wait_s"]==0.)


def trial(mode,s,arm,rep,rank,nv,gpu):
    assert mode=="raw"
    if arm not in CONFIG:
        q=prior.ORIGINAL(mode,s,arm,rep,rank,nv,gpu)
        return dict(**q,worker_s=q["map_s"],overlap_s=0.)
    refroot=bench.TRACKS[mode]/"external"/s
    ref,=read(refroot/"verified.csv")
    raw=refroot/"mav0"
    d=bench.STORE/mode/f"r{rep}"/s/arm
    dest=d/"done.json"
    source,concurrent,paged,profile=CONFIG[arm]
    path,kind,stride,_,_=prior.recipe(source)
    assert digest(path)==kind["export"] and digest(prior.BINARY)==PINNED
    signature=dict(mode=mode,scene=s,arm=arm,rep=rep,order=rank,mapper=digest(program(arm)),
                   tracker=digest(bench.FRONT),params=kind["export"])
    if dest.exists():
        q=json.loads(dest.read_text())
        assert all(q[k]==v for k,v in signature.items()) and q["log"]==digest(d/"stdout.log")
        confirm(arm,json.loads((d/"stdout.log").read_text()),d,ref,raw)
        return q
    d.mkdir(exist_ok=True,parents=True)
    incoming=d/"tracker/mav0"
    registered,=read(refroot/"chain.csv")
    assert (registered["tracker"],registered["track"])==(signature["tracker"],ref["track"])
    tracker=[bench.FRONT,"--input",source_folder(s,4),"--out",incoming.parent,"--stride","4",
             "--method","orb","--features","512","--threads","12"]
    env=dict(os.environ,OMP_NUM_THREADS="12",OMP_WAIT_POLICY="PASSIVE")
    cmd=[program(arm),"--input",incoming,"--out",d/"return","--stride",str(stride),
         "--model",path,"--profile",profile,"--policy","learned"]
    if arm!="old":
        cmd+=["--storage","paged" if paged else "resident","--source-ready","pipe" if concurrent else "now"]
    start=resource.getrusage(resource.RUSAGE_CHILDREN)
    front,worker,overlap,elapsed,meter=execute(tracker,cmd,env,d,concurrent,nv,gpu)
    end=resource.getrusage(resource.RUSAGE_CHILDREN)
    assert 0.<=overlap<min(front,worker)
    assert concurrent==(overlap>0.)
    info=json.loads((d/"front.log").read_text())
    assert info["writes"]==info["scheduled"]==int(registered["writes"])
    assert digest(d/"tracker/registration.csv")==registered["raw_path_sha"]
    for f in ("gt_trajectory.csv","rgb0/data.csv","depth0/data.csv"):
        assert digest(incoming/f)==digest(raw/f)
    obs,sha=files(incoming)
    assert sha==registered["sensor"]==ref["sensor"] and len(obs)==info["writes"]
    record=json.loads((d/"stdout.log").read_text())
    confirm(arm,record,d,ref,raw)
    assert record["prepared_s"]<=worker and worker+front-overlap<=elapsed+1.e-8
    (d/"field.sg16").symlink_to(Path("return/field.sg16"))
    own,peers,external,rss=zip(*meter)
    row=dict(**signature,**{k:record[k] for k in ("map_id","sensor","writes","points","output_bytes","camera")},
            track=ref["track"],log=digest(d/"stdout.log"),process_s=elapsed,track_s=front,map_s=worker-overlap,
            cpu_s=end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,peak_mib=max(own)/2**20,
            rss_bytes=max(rss),other_peak_mib=max(external)/2**20,concurrent=int(max(peers)>0),
            samples=len(own),worker_s=worker,overlap_s=overlap)
    temp=dest.with_suffix(".part")
    temp.write_text(json.dumps(row,allow_nan=False))
    temp.replace(dest)
    print(s,arm,rep,round(elapsed,4),round(overlap,4),row["peak_mib"],row["other_peak_mib"],flush=True)
    return row


@contextmanager
def setup(batch):
    assert batch in ("probe","paired","repeat")
    with patch.multiple(bench,BIN=PROGRAM,RULES=METHODS,ORDER=ORDER,trial=trial,OUT=ROOT/f"results/v3bh/{batch}",
                        STORE=HOME/"clock"/batch):
        yield


def details(observations):
    records=[]
    for q in observations:
        s,arm=q["scene"],q["arm"]
        if arm not in CONFIG:
            continue
        d=bench.STORE/"raw"/("r"+str(q["rep"]))/s/arm
        parent=bench.TRACKS["raw"]/"external"/s
        ref,=read(parent/"verified.csv")
        metadata=json.loads((d/"stdout.log").read_text())
        confirm(arm,metadata,d,ref,parent/"mav0")
        assert digest(program(arm))==q["mapper"] and metadata["map_id"]==q["map_id"]
        extra=dict(paged=0,deferred=0,wait_s=0.) if arm=="old" else {}
        records.append(dict(scene=s,arm=arm,rep=q["rep"],**metadata,**extra))
    return records


def pilot():
    import pynvml as nv
    import numpy as np
    from splatgain.v3x_compact import unpack
    nv.nvmlInit()
    try:
        obs=[]
        checks=[]
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        for s in ("1_desk2","1_room"):
            d=bench.STORE/f"raw/r0/{s}"
            for arm in CONFIG:
                q=trial("raw",s,arm,0,len(obs),nv,gpu)
                obs.append(q)
                if arm=="fine":
                    continue
                a=unpack((d/"old/field.sg16").read_bytes())
                b=unpack((d/arm/"field.sg16").read_bytes())
                assert a.shape==b.shape
                old,new=[json.loads((d/k/"stdout.log").read_text()) for k in ("old",arm)]
                assert all(old[k]==new[k] for k in ("owner","source","sensor","model","camera","ray_hits"))
                P,Q=[np.fromfile(d/k/"return/poses.f32","<f4").astype(float) for k in ("old",arm)]
                diff=np.linalg.norm(a[:,:3]-b[:,:3],axis=1)
                checks.append(dict(scene=s,arm=arm,action_same=int(old["action"]==new["action"]),
                      max_pose=float(abs(P-Q).max()),mean_center_um=float(diff.mean()*1.e6),
                      active_change=int(((a[:,10]>0.)!=(b[:,10]>0.)).sum()),
                      peak_change=int((a[:,10]!=b[:,10]).sum())))
        assert len(obs)==14 and len(checks)==12
        bench.OUT.mkdir(exist_ok=True,parents=True)
        publish(bench.OUT,"times",obs)
        publish(bench.OUT,"details",details(obs))
        publish(bench.OUT,"compared",checks)
        # Failure to send a successful tracker acknowledgement must block the map.
        d=bench.STORE/"missing"
        p=sp.run([BINARY,"--input",d/"unavailable","--out",d/"delivery",
            "--model",prior.recipe("au4")[0],"--source-ready","pipe"],input=b"",capture_output=True)
        assert p.returncode!=0 and not (d/"delivery").exists() and b"no successful" in p.stderr
        print("verified closed input on absent acknowledgement",flush=True)
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    assert __debug__
    op,batch=sys.argv[1:]
    with setup(batch):
        if op=="pilot":
            pilot()
        elif op=="run":
            bench.run("raw")
        elif op=="score":
            rows=read(bench.OUT/"raw_times.csv")
            publish(bench.OUT,"raw_details",details(rows))
            bench.check("raw")
        else:
            raise ValueError(op)
