"""Secondary comparator using every pose returned by the external backend, with the strict test intact."""
import csv
import json
import os
import re
import sys
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from experiments.v7_map import ROOT,setup,run,read,source,emit,sha,atomic,PRIVATE
from experiments.v7_private_go import HOME,LEVELS
from experiments.v7_prior_pose import FOLDS
from experiments.v7_profile import mapper,build_seed
from experiments.v3ad_baseline import files
from experiments.eth_audit import compare,entries
from experiments.v5_summary import verify_group
from splatgain.v7_service import map_inputs,load_weights
from splatgain.v5_wire import decode

DEST=ROOT/"returned_pose"


def inspect(s,level):
    assert s in PRIVATE and level in LEVELS
    inputs=HOME/level/"inputs"/s
    d=HOME/level/"solver/runs"/s
    inlet=inputs/"tracker/mav0"
    receipt=json.loads((inputs/"seal.json").read_text())
    expected=receipt["writes"]
    records,signature=files(inlet)
    assert len(records)==expected and receipt["sensor"]==signature
    poses=inlet/"gt_trajectory.csv"
    assert sha(poses)==receipt["camera"]
    trial=d/"goRun/gt_trajectory.csv-gs.csv"
    status=int((d/"exit").read_text())
    log=(d/"stdout.log").read_text(errors="replace")
    pairs=[tuple(map(int,p))for p in re.findall(r"SG8 RETURN (\d+) (\d+)",log)]
    stamps=[int(r["#timestamp [ns]"])for r in records]
    exact=pairs==[(t,t)for t in stamps]
    complete=exact and status==0 and "20/20"in log and "Processing complete."in log and not (
           "SG8 DROP"in log or "GS integration failed"in log)
    row=dict(scene=s,resolution=level,valid=0,strict=0,status=status,exact=int(exact),
             writes=expected,paired=len(pairs),drops=log.count("SG8 DROP"),
             max_m="",max_rad="",go_points=0,own_points=0)
    if not complete:
        return row,None
    info=compare(poses,trial)
    assert info["rows"]==expected
    summary,=read(next((d/"goRun").glob("*run_summary.csv")))
    assert int(summary["keyframes"])==expected
    path=d/"goRun"/"gs"/"merged"/f"iteration_{expected}"/"point_cloud.ply"
    from experiments.v3h_render import numbers
    points=int(summary["final_global_gaussian_count"])
    assert numbers(path).shape==(points,62)
    strict=max(info["max_m"],info["max_rad"])<1.e-6
    row.update(valid=1,strict=int(strict),max_m=info["max_m"],max_rad=info["max_rad"],go_points=points)
    return row,(trial,path,sha(path))


@torch.inference_mode()
def replay(s,level):
    setup()
    torch.cuda.set_per_process_memory_fraction(.117)
    d=HOME/level/"solver/runs"/s
    while not (d/"exit").exists()or (d/"exit").stat().st_size==0:
        if subprocess.run(["tmux","has-session","-t","=sg7-privatego"],stderr=subprocess.DEVNULL).returncode:
            if not (d/"exit").exists():
                raise RuntimeError("external solver did not finish "+s+" "+level)
        time.sleep(8)
    row,result=inspect(s,level)
    out=DEST/level/s
    out.mkdir(exist_ok=True,parents=True)
    if result is None:
        atomic(out/"seal.json",dict(row=row))
        return
    returned,ply,key=result
    sensor=HOME/"low"/"inputs"/s/"tracker/mav0"
    src=out/"mav0"
    src.mkdir(exist_ok=True)
    for tag in ("rgb0","depth0"):
        path=src/tag
        if not path.exists():
            path.symlink_to(sensor/tag,target_is_directory=True)
        assert path.samefile(sensor/tag)
    t,p=entries(returned)
    clone=src/"gt_trajectory.csv"
    with clone.open("w",newline="")as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("timestamp px py pz qx qy qz qw".split())
        for stamp,value in zip(t,p,strict=True):
            w.writerow([int(stamp),*value])
    time_code,geometry=entries(clone)
    assert np.array_equal(time_code,t)and np.array_equal(geometry,p)
    c,z,k,T,_=source(s,"direct")
    assert len(T)==len(p)
    # Use the returned poses literally. Do not replace a translation or quietly drop the last frame.
    T=T.copy()
    T[:,:3,:3]=Rotation.from_quat(p[:,3:]).as_matrix()
    T[:,:3,3]=p[:,:3]
    g=build_seed(mapper(),src,out/"seed.sg16",k)
    if level=="low":
        c,z=c[:,1::4,1::4],z[:,1::4,1::4]
        k=[k[0]/4,k[1]/4,(k[2]-1)/4,(k[3]-1)/4]
    from experiments.v7_sources import write_hash
    meta=json.loads((HOME/level/"inputs"/s/"seal.json").read_text())
    assert write_hash(c,z)==meta["sensor"]
    weights,=read(ROOT/"results/inference.csv")
    net=load_weights(ROOT/"inference"/weights["file"],weights["sha256"])
    raw=map_inputs(net,c,z,k,T,g,np.empty((0,19),dtype="d"),"protected")
    field=out/"own.sgx"
    field.write_bytes(raw)
    row["own_points"]=len(decode(raw))
    assert key==sha(ply)
    atomic(out/"seal.json",dict(row=row,cloud=key,requested=meta["camera"],sensor=meta["sensor"],
           exported=sha(returned),clone=sha(clone),own=sha(field),weight=weights["sha256"]))
    print(row)


def check(s,level):
    d=DEST/level/s
    info=json.loads((d/"seal.json").read_text())
    table=info["row"]
    if not table["valid"]:
        return table,None
    out=HOME/level/"solver/runs"/s/"goRun"
    returned=out/"gt_trajectory.csv-gs.csv"
    p=out/"gs/merged"/("iteration_"+str(table["writes"]))/"point_cloud.ply"
    clone=d/"mav0/gt_trajectory.csv"
    assert info["exported"]==sha(returned) and info["clone"]==sha(clone)
    assert all(np.array_equal(a,b)for a,b in zip(entries(returned),entries(clone),strict=True))
    assert sha(d/"own.sgx")==info["own"]and sha(p)==info["cloud"]
    return table,(d/"own.sgx",p)


def score(n):
    from experiments.v7_pose_table import paired,frozen
    from experiments.v7_relocate import saved
    scene="lap"+str(n)
    fields={"protected":frozen(scene)}
    for level in LEVELS:
        meta,paths=check(scene,level)
        if paths:
            fields["self_"+level],fields["go_"+level]=paths
    poses=saved(n)
    jobs=[(a+"_"+v,p,poses[v])for v in ("identity","full")for a,p in fields.items()]
    emit.save(f"returned_score_{n}",paired(n,jobs))


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==4:
        replay(*sys.argv[2:])
    elif len(sys.argv)==3:
        score(int(sys.argv[2]))
    elif sys.argv[1]=="build":
        tasks={level+"_"+s:(set(),"v7_returned",["build",s,level],[f"returned_pose/{level}/{s}/seal.json"])
                for s in PRIVATE for level in LEVELS}
        run("returned_pose",tasks,1)
        emit.save("returned_pose",[check(s,level)[0]for s in PRIVATE for level in LEVELS])
    else:
        verify_group(ROOT,"returned_pose",6)
        verify_group(ROOT,"pose_service",3)
        tasks={str(n):(set(),"v7_returned",["score",str(n)],[f"results/returned_score_{n}.csv"])for n in FOLDS}
        run("returned_score",tasks,2)
        emit.save("returned_score",[r for n in FOLDS for r in read(ROOT/f"results/returned_score_{n}.csv")])
