"""Gate writing-camera corrections with a disjoint RGB-D lattice. Never consult held-out image channels."""
import json
import os
import sys
from unittest.mock import patch

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v5_packets import inputs
from experiments.v8_condition_data import SCENES,LAPS
from experiments.v8_birth_data import fetch
from experiments.v8_extra import SITES,recorded,data
from experiments.v8_joint_maps import DEST as EARLY,MODES,SEEDS,PARTS
from experiments.v8_joint_truth import SET,tracks
from experiments.v8_camera_diagnostic import difference,rms,align
from experiments.v8_store import V7,gpu,init,parts,store,reopen,pack
from experiments.v8_ray_compare import sealed
from splatgain.v8_exchange import exchange
from splatgain.v8_admit import accept,candidates
from splatgain.v8_joint_write import moved
from splatgain.v8_write_pose import relative

DEST=ROOT/"admission"
TYPES=("joint","plain","pool","outer","unpaired")
MODELS=("analytic",*(f"{k}_{n}"for n in SEEDS for k in TYPES))
CHOSEN=("joint_11","unpaired_11")
ACTIONS=tuple((a,k) for k in MODELS for a in (("guard","mean","half","wrong")if k in CHOSEN else ("guard",)))
LABELS=tuple(a+"__"+k for a,k in ACTIONS)
assert len(LABELS)==22


def observations(s,reference):
    assert s in SCENES
    c,z,k,t,_=data(s)if s in SITES else inputs(V7/"inputs"/s)
    if s in LAPS:
        from experiments.v4_sources import legacy
        with legacy():
            from experiments.v3j_protocol import keep,lap
        frames=[i for i in keep(int(s[-1]))if i%32==0]
        ids=np.asarray([lap(i)for i in frames])
        tag=ids!=ids[0]
        assert len(tag)==len(t)and int(s[-1])not in ids
    else:
        tag=(np.arange(len(t))%2)==1
    poses=gpu(t)
    anchors=gpu(np.flatnonzero(~tag),torch.long)
    active=gpu(np.flatnonzero(tag),torch.long)
    assert torch.allclose(poses[active],reference,atol=1.e-5,rtol=0.)
    # The editor receives pixels 1,5,9,... in each dimension. This audit uses 3,7,11,...
    color=gpu(c[:,3::4,3::4].copy())/255.
    depth=gpu(z[:,3::4,3::4].copy())/5000.
    return poses,anchors,active,depth,color,(k[0]/4.,k[1]/4.,(k[2]-3.)/4.,(k[3]-3.)/4.)


def track_table(s,mode):
    task,=[f"build_{j}"for j,g in enumerate(PARTS)if s in g]
    receipt=json.loads((ROOT/f"receipts/joint_motion_{task}.json").read_text())
    p=EARLY/s/mode/"trajectory.npz"
    assert receipt["outputs"][p.relative_to(ROOT).as_posix()]==sha(p)
    with np.load(p,allow_pickle=False)as file:
        return {k:gpu(file[k])for k in MODELS}


@torch.no_grad()
def build(s,publish=True):
    init()
    examples=fetch(s)
    stream=observations(s,examples[0]["pose"])
    natural=examples[0]["pose"]
    reference={}
    info=[]
    for mode,sample in zip(MODES,examples,strict=True):
        directory=DEST/s/mode
        if publish:
            directory.mkdir(exist_ok=False,parents=True)
        source=EARLY/s/mode
        begin=sample["pose"]
        donors=track_table(s,mode)
        poses={}
        ledger=[]
        for key in MODELS:
            scales=candidates(begin,donors[key])
            choices,blocks=accept(scales,*stream)
            original=sealed(source,key)
            for action in (("guard","mean","half","wrong")if key in CHOSEN else ("guard",)):
                name=action+"__"+key
                ix=choices[action]
                t=scales[torch.arange(len(ix),device=ix.device),ix]
                revised=moved(sample,t)
                raw=exchange(pack(sample["a"].cpu().numpy(),revised.cpu().numpy()),original)
                if publish:
                    ledger.append(store(directory,name,raw,len(original)))
                if mode=="natural":
                    reference[name]=t
                change,angle=relative(natural,t)
                delta,rotation=relative(reference[name],t)
                step,turn=relative(begin,t)
                poses[name]=t.cpu().numpy()
                totals=ix.bincount(minlength=4).tolist()
                info.append(dict(scene=s,condition=mode,arm=name,cameras=len(t),low_support=int((blocks<12).sum()),
                         zero=totals[0],quarter=totals[1],half=totals[2],full=totals[3],
                         translation_mm=change,rotation_mrad=angle,response_mm=delta,response_mrad=rotation,
                         increment_mm=step,increment_mrad=turn))
        assert tuple(poses)==LABELS
        if publish:
            np.savez(directory/"trajectory.npz",**poses)
            atomic(directory/"sealed.json",ledger)
        print(s,mode,len(poses),flush=True)
    if publish:
        save("admission_"+s,info)
    return info


def camera_read(s, *, root=DEST, labels=LABELS, group="admission"):
    t,times,ref=tracks(s)
    previous=[i for i in range(0,len(t),2)if times[i]in ref]
    active=[i for i in range(1,len(t),2)if times[i]in ref and i>previous[0]]
    anchors=[previous[np.searchsorted(previous,i)-1]for i in active]
    y=np.stack([ref[times[i]]for i in active])
    older=np.stack([ref[times[i]]for i in previous])
    global_rigid,_=align(older,t[previous])
    local=t[anchors]@np.linalg.inv(np.stack([ref[times[j]]for j in anchors]))
    query={"first":t[previous[0]]@np.linalg.inv(older[0])@y,"rigid":global_rigid@y,"local":local@y}
    output=[]
    for mode in MODES:
        path=root/s/mode/"trajectory.npz"
        task=json.loads((ROOT/f"receipts/{group}_make_{s}.json").read_text())
        assert sha(path)==task["outputs"][path.relative_to(ROOT).as_posix()]
        with np.load(path,allow_pickle=False)as rec:
            assert tuple(rec.files)==labels
            for k in labels:
                row=dict(scene=s,condition=mode,arm=k,pairs=len(active))
                for code,view in query.items():
                    dt,dw=difference(view,rec[k][np.array(active)//2].astype("d"))
                    row[code+"_mm"]=rms(dt)*1000.
                    row[code+"_deg"]=rms(dw)
                output.append(row)
    save(group+"_truth_"+s,output)


@torch.inference_mode()
def grade(s, *, root=DEST, labels=LABELS, group="admission"):
    from experiments import v8_panel,v7_unseal
    init()
    if s in SITES:
        compact=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        compact=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    original={(v["condition"],v["arm"]):v for v in read(ROOT/"results/joint_motion_score.csv")if v["scene"]==s}
    out=[]
    for m in MODES:
        ref=sealed(EARLY/s/m,"separate")
        fields=[compact,("separate",tuple(gpu(v)for v in parts(ref)),"mix_rgb")]
        fields.extend((k,tuple(gpu(v)for v in parts(buf)),"mix_rgb")for k,buf in reopen(root/s/m,labels))
        if s in SITES:
            temp=root/"audit"/s/m
            (temp/"results").mkdir(parents=True,exist_ok=False)
            with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=temp),patch.object(v8_panel,"probes",v7_unseal.probes):
                rows=v8_panel.score(s,fields)
            q,=[v for v in read(V7/"results/fresh_queries.csv")if v["scene"]==s]
            assert json.loads((temp/"results"/(s+".json")).read_text())["hash"]==q["hash"]
        else:
            rows=v8_panel.score(s,fields)
            v8_panel.validate(s,rows)
        for v in rows[:2]:
            assert all(v[k]==int(original[m,v["arm"]][k])for k in ("valid","views","lost","ok10","ok2","close","miss","distant","sse"))
        out.extend(dict(condition=m,**r)for r in rows)
    save(group+"_score_"+s,out)
    if s in SET:
        camera_read(s,root=root,labels=labels,group=group)


def queue():
    jobs={}
    for s in SCENES:
        files=[f"admission/{s}/{m}/{f}"for m in MODES for f in ("sealed.json","trajectory.npz",*(a+".bin"for a in LABELS))]
        jobs["make_"+s]=(set(),"v8_admit",["make",s],files+[f"results/admission_{s}.csv"])
    deps=set(jobs)
    for s in SCENES:
        output=[f"results/admission_score_{s}.csv"]
        if s in SET:
            output.append(f"results/admission_truth_{s}.csv")
        jobs["read_"+s]=(deps,"v8_admit",["score",s],output)
    run("admission",jobs,4)
    for tag in ("admission","admission_score","admission_truth"):
        save(tag,[r for s in (SET if tag=="admission_truth"else SCENES)for r in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        command,s=sys.argv[1:]
        assert s in SCENES
        {"make":build,"score":grade}[command](s)
