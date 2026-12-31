"""Reproject a new set of writing observations after estimated pose correction.

Reference transforms define a repeatable *perturbation*, not physical truth. Frozen scoring cameras
and the third traversal never enter this builder.
"""
import os
import sys
from time import perf_counter

import torch
import numpy as np

from experiments.v4_sources import TUM, SCAN, ETH, read
from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_controls import save
from experiments.v8_data import LAPS
from experiments.v8_expose import stream
from experiments.v8_store import init, pack as encode, store, reopen, V7, gpu, parts
from experiments.v8_shared_train import restore, SETTINGS
from splatgain.v8_groups import proposals, pack
from splatgain.v8_shared import links
from splatgain.v8_write_pose import pose_step, relative, perturb, robust, collect
from splatgain.v8_witness import evidence


HOME = ROOT/"write_pose"
CASES = ("natural","offset")
SITES = TUM+SCAN+ETH+LAPS
MODELS = ("shared","plain","pool","outer","wrong")
ARMS = ("raw","analytic","pose_only","map_only","reversed",*MODELS)


def split(s, n, device):
    if s in LAPS:
        from experiments.v7_visits import split as traversals
        group = torch.as_tensor(traversals(s,n),device=device).long()
    else:
        group = torch.arange(n,device=device)%2
    assert group.bincount(minlength=2).min() >= 4
    return group


def packet_for(s, inputs, mode):
    t,k,z,rgb = inputs
    group = split(s,len(t),t.device)
    old,live = (group==0),(group==1)
    start = t[live] if mode=="natural" else perturb(t[live])
    original = t[live]
    plan = t.clone()
    plan[live] = start
    oa = min(180000, int(old.sum())*2000)
    ob = min(180000, len(start)*2000)
    a = proposals(t[old],k,z[old],rgb[old],oa)
    def rebuild(cameras):
        return proposals(cameras,k,z[live],rgb[live],ob)
    b = rebuild(start)
    e = evidence(torch.cat([a,b]),plan,k,z,rgb,group,count=min(8,int(group.bincount().min())))
    ea,eb = e.split([len(a),len(b)])
    # Only the new observation group receives camera variables.
    p = pack(a,b,ea,eb,start,k,z[live],rgb[live],cap=12)
    p["axial"] = start[p["camera"],:3,2]
    return original, start, (a,b), p, rebuild


def predict(kind,pair,batch):
    model = restore(kind,11)
    batch["graph"] = links(batch,SETTINGS[kind][1])
    captured = []
    def hook(_, args, result):
        captured.append(result[0].twist)
    handle = model.solver.register_forward_hook(hook)
    try:
        maps,_,_ = model(pair,batch)
    finally:
        handle.remove()
    assert len(captured)==1
    return maps,captured[0]


@torch.inference_mode()
def build(s):
    init()
    source = stream(s)
    records=[]
    unperturbed = {}
    for mode in CASES:
        dest = HOME/s/mode
        dest.mkdir(exist_ok=False,parents=True)
        t0=perf_counter()
        reference,start,pair,batch,rebuild=packet_for(s,source,mode)
        a,b = pair
        size = 148+20*(len(a)+len(b))
        torch.cuda.synchronize()
        prep=perf_counter()-t0
        entries,trajectory = [],{}
        def emit(name,u,v,pose):
            err_m,err_r=relative(reference,pose)
            delta_m,delta_r=relative(start,pose)
            if mode=="natural":
                unperturbed[name]=pose.clone()
            response_m,response_r=relative(unperturbed[name],pose)
            raw=encode(u.cpu().numpy(),v.cpu().numpy())
            entries.append(store(dest,name,raw,size))
            trajectory[name]=pose.cpu().numpy()
            records.append(dict(scene=s,mode=mode,arm=name,groups=len(batch["camera"]),old=len(a),new=len(b),
                                input_cameras=len(source[0]),live=len(start),active=batch["camera"].unique().numel(),
                                output_bytes=len(raw),translation_mm=err_m,rotation_mrad=err_r,change_mm=delta_m,
                                change_mrad=delta_r,response_mm=response_m,response_mrad=response_r,prepare_s=prep))
        emit("raw",a,b,start)
        shift=robust(batch["r"],batch["j"],batch["camera"],len(start))
        camera=pose_step(start,shift)
        emit("analytic",a,rebuild(camera),camera)
        for kind in MODELS:
            (aa,bb),twists=predict(kind,pair,batch)
            shift,_ = collect(twists,batch["camera"],len(start))
            def update(scale):
                revised = pose_step(start,scale*shift)
                fresh = rebuild(revised)
                assert len(fresh)==len(b) and torch.equal(fresh[:,10:],b[:,10:])
                # Preserve physical point indices and reorient the proposal at its corrected source.
                value=bb.clone()
                value[:,:3]+=fresh[:,:3]-b[:,:3]
                value[:,3:7]=fresh[:,3:7]
                return value,revised
            value,pose = update(1.)
            if kind=="shared":
                emit("pose_only",a,rebuild(pose),pose)
                emit("map_only",aa,bb,start)
                wrong,rev = update(-1.)
                emit("reversed",aa,wrong,rev)
            emit(kind,aa,value,pose)
        assert tuple(e["arm"]for e in entries)==ARMS
        np.savez(dest/"trajectory.npz",**trajectory)
        atomic(dest/"sealed.json",entries)
    save("pose_write_"+s,records)


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps,score,validate
    init()
    fields=[v for v in maps(s,False) if v[0] in ("compact","separate")]
    for mode in CASES:
        for name,data in reopen(HOME/s/mode, ARMS):
            fields.append((mode+"__"+name,tuple(gpu(v)for v in parts(data)),"mix_rgb"))
    rows=score(s,fields)
    validate(s,rows)
    for r in rows[2:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save("pose_read_"+s,rows)


def queue():
    jobs={}
    for s in SITES:
        names=[f"write_pose/{s}/{m}/{f}"for m in CASES for f in
               ("trajectory.npz","sealed.json",*(k+".bin"for k in ARMS))]
        jobs["build_"+s]=(set(),"v8_camera",["build",s],names+[f"results/pose_write_{s}.csv"])
    deps=set(jobs)
    for s in SITES:
        jobs["score_"+s]=(deps,"v8_camera",["grade",s],[f"results/pose_read_{s}.csv"])
    run("write_pose",jobs,6)
    for stage in ("write","read"):
        save("pose_"+stage,[v for s in SITES for v in read(ROOT/f"results/pose_{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s=sys.argv[1:]
        assert s in SITES
        {"build":build,"grade":grade}[task](s)
    else:
        queue()
