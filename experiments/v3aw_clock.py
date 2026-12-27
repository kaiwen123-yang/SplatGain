"""Time the complete native learned program in independent, matched processes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
from experiments import v3ag_clock as bench
from experiments.v3ad_sensor import source_folder,digest,read,publish
from experiments.v3ap_clock import PROGRAM,METHODS,ROOT
from splatgain.v3x_compact import unpack

HOME=ROOT/"inference"
BINARY=HOME/"native/sgrev_au"
PLAN={"au4":("au","joint",4,"full","learned"),"au3":("au","joint",3,"full","learned"),
      "short4":("au","joint",4,"short","learned"),"ah4":("ah","joint",4,"full","learned"),
      "plain4":("au","plain",4,"full","learned"),"pool4":("au","pool",4,"full","learned"),
      "mute4":("au","joint",4,"full","mute")}
ORDER=("au4","compact","plain4","ah4","go","pool4","short4","mute4","au3")
ORIGINAL=bench.trial


def recipe(arm):
    family,kind,spacing,profile,policy=PLAN[arm]
    name=HOME/f"weights/{family}_{kind}_11.sgnet"
    meta,=[r for r in read(ROOT/"results/v3aw"/f"{family}_weights_11.csv") if r["kind"]==kind]
    return name,meta,spacing,profile,policy


def command(arm,incoming,out):
    path,_,spacing,profile,policy=recipe(arm)
    return [BINARY,"--input",incoming,"--model",path,"--out",out,"--profile",profile,
            "--policy",policy,"--stride",str(spacing)]


def check_output(arm,p,folder,ref,original):
    path,meta,stride,profile,policy=recipe(arm)
    assert p["sensor"]==ref["sensor"] and p["writes"]==int(ref["writes"])
    assert p["model"]==meta["export"] and p["weights"]==meta["parameters_sha"]
    assert p["parameters"]==int(meta["parameters"]) and p["messages"]==int(meta["channels"])
    assert p["nomination"]=="reference" and p["seed"]==11 and (p["stride"],p["profile"],p["policy"])==(stride,profile,policy)
    assert (p["ray_hits"]>0)==(p["messages"]==66)
    assert p["camera"]==digest(original/"gt_trajectory.csv")
    assert 0<=p["active"]<=p["born"]<=p["points"]-p["old"] and p["changed"]<=p["old"]
    src=folder/"return"
    field=src/"field.sg16"
    poses=src/"poses.f32"
    assert p["pose_sha"]==digest(poses) and p["map_id"]==digest(field)
    assert p["output_bytes"]==field.stat().st_size==p["points"]*16+72
    assert p["pose_bytes"]==poses.stat().st_size==p["writes"]*64
    T=np.fromfile(poses,"<f4").reshape(-1,4,4)
    assert np.isfinite(T).all() and np.allclose(T[:,3,:],[0.,0.,0.,1.])
    assert np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-5)
    assert np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5)
    from scipy.spatial.transform import Rotation
    headers=read(original/"gt_trajectory.csv")
    centers=np.array([[float(q["p"+k]) for k in "xyz"] for q in headers])
    rot=Rotation.from_quat([float(headers[0]["q"+k]) for k in "xyzw"]).as_matrix()
    assert np.allclose(T[0,:3,:3],rot,atol=1.e-6) and np.allclose(T[0,:3,3],centers[0],atol=1.e-6)
    actual=1000.*np.linalg.norm(T[:,:3,3]-centers.astype("f"),axis=1).mean()
    assert abs(p["shift_mm"]-actual)<1.e-4
    decoded=unpack(field.read_bytes())
    assert int((decoded[p["old"]:,10]>0.).sum())==p["active"]
    assert len(decoded)==p["points"] and p["prepared_s"]>0.


def trial(mode,s,arm,rep,rank,nv,gpu):
    if arm not in PLAN:
        return ORIGINAL(mode,s,arm,rep,rank,nv,gpu)
    raw=mode=="raw"
    root=bench.TRACKS[mode]/"external"/s
    ref,=read(root/"verified.csv")
    original=root/"mav0"
    directory=bench.STORE/mode/f"r{rep}"/s/arm
    dest=directory/"done.json"
    log=directory/"stdout.log"
    model,meta,*_=recipe(arm)
    signature=dict(mode=mode,scene=s,arm=arm,rep=rep,order=rank,mapper=digest(BINARY),
                   tracker=digest(bench.FRONT) if raw else "",params=meta["export"])
    if dest.exists():
        saved=json.loads(dest.read_text())
        assert all(saved[k]==v for k,v in signature.items()) and saved["log"]==digest(log)
        check_output(arm,json.loads(log.read_text()),directory,ref,original)
        return saved
    directory.mkdir(parents=True,exist_ok=True)
    incoming=directory/"tracker/mav0" if raw else original
    cmd=command(arm,incoming,directory/"return")
    if raw:
        entry,=read(root/"chain.csv")
        assert (entry["tracker"],entry["track"])==(signature["tracker"],ref["track"])
        tracker=[bench.FRONT,"--input",source_folder(s,4),"--out",incoming.parent,
                 "--stride","4","--method","orb","--features","512","--threads","12"]
        tracking=dict(os.environ,OMP_NUM_THREADS="12",OMP_WAIT_POLICY="PASSIVE")
    env=os.environ.copy()
    usage0=resource.getrusage(resource.RUSAGE_CHILDREN)
    begin,t0,watch=None,0.,[]
    if raw:
        begin,end,watch=bench.execute(tracker,directory,tracking,directory/"front.log",nv,gpu)
        t0=end-begin
        for key in ("cam0","cam1"):
            (incoming/key).symlink_to("rgb0",target_is_directory=True)
    mid,stop,meter=bench.execute(cmd,directory,env,log,nv,gpu)
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    total=stop-(begin if raw else mid)
    if raw:
        from experiments.v3ad_baseline import files
        status=json.loads((directory/"front.log").read_text())
        assert status["writes"]==status["scheduled"]==int(entry["writes"])
        assert digest(incoming.parent/"registration.csv")==entry["raw_path_sha"]
        for item in ("gt_trajectory.csv","rgb0/data.csv","depth0/data.csv"):
            assert digest(incoming/item)==digest(original/item)
        obs,identifier=files(incoming)
        assert len(obs)==status["writes"] and identifier==entry["sensor"]==ref["sensor"]
    q=json.loads(log.read_text())
    check_output(arm,q,directory,ref,original)
    (directory/"field.sg16").symlink_to(Path("return")/"field.sg16")
    mem,peers,other,rss=zip(*(watch+meter))
    assert max(mem)<2**40 and max(other)<2**40 and stop-mid>=q["prepared_s"]
    fields=("map_id","sensor","writes","points","output_bytes","camera")
    row=dict(**signature,**{k:q[k] for k in fields},track=ref["track"],log=digest(log),process_s=total,
             track_s=t0,map_s=stop-mid,cpu_s=usage.ru_utime+usage.ru_stime-usage0.ru_utime-usage0.ru_stime,
             peak_mib=max(mem)/2**20,rss_bytes=max(rss),other_peak_mib=max(other)/2**20,
             concurrent=int(max(peers)>0),samples=len(mem))
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(row,allow_nan=False))
    tmp.replace(dest)
    print(mode,s,arm,rep,round(total,4),q["born"],round(row["peak_mib"],1),flush=True)
    return row


@contextmanager
def clocks(batch):
    assert batch in ("probe","paired","repeat")
    with patch.multiple(bench,BIN=PROGRAM,RULES=METHODS,ORDER=ORDER,trial=trial,
                        OUT=ROOT/f"results/v3aw/{batch}",STORE=HOME/"clock"/batch):
        yield


def components(rows):
    output=[]
    for arm in PLAN:
        model,meta,*_=recipe(arm)
        assert digest(model)==meta["export"]
    for q in rows:
        if q["arm"] not in PLAN:
            continue
        mode,s,arm,rep=q["mode"],q["scene"],q["arm"],q["rep"]
        folder=bench.STORE/mode/f"r{rep}"/s/arm
        record=json.loads((folder/"stdout.log").read_text())
        assert digest(BINARY)==q["mapper"] and record["map_id"]==q["map_id"]
        source=bench.TRACKS[mode]/"external"/s
        h,=read(source/"verified.csv")
        check_output(arm,record,folder,h,source/"mav0")
        output.append(dict(mode=mode,scene=s,arm=arm,rep=rep,**record))
    return output


def precheck():
    import pynvml as nv
    nv.nvmlInit()
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        records=[]
        with clocks("probe"):
            for k,a in enumerate(PLAN):
                mode="raw" if k%2==0 else "fixed"
                records.append(trial(mode,"1_desk2",a,0,k,nv,gpu))
            details=components(records)
            assert len(details)==7
            bench.OUT.mkdir(exist_ok=True,parents=True)
            publish(bench.OUT,"times",records)
            publish(bench.OUT,"details",details)
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="pilot":
        precheck()
    else:
        task,mode,batch=sys.argv[1:]
        assert task in ("run","score") and mode in bench.TRACKS and batch in ("paired","repeat")
        with clocks(batch):
            if task=="run":
                bench.run(mode)
            else:
                details=components(read(bench.OUT/f"{mode}_times.csv"))
                assert len(details)==84
                publish(bench.OUT,mode+"_details",details)
                bench.check(mode)
