"""Pair a real camera response with an actual serialized map before computing query metrics."""
import json
import os
import sys
from unittest.mock import patch
import numpy as np
import torch

from experiments.v4_queue import ROOT,sha,run,atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_store import V7,init,pack,parts,store,reopen,gpu
from experiments.v8_birth_data import SCENES,fetch
from experiments.v8_extra import SITES,recorded,data
from experiments.v8_joint_fit import KINDS,SEEDS,load,new_model
from splatgain.v8_joint_write import moved,correct
from splatgain.v8_write_pose import relative,robust,pose_step


DEST=ROOT/"joint_motion"
MODES=("natural","offset")
TRAINED=tuple(f"{k}_{n}"for n in SEEDS for k in KINDS)
TESTS=("camera","surface","reverse","wrongcamera","omit_owner","fixed","mute","swap","misplace",
       "transpose","nobias","newonly","oldonly","longer","repeat")
NAMES=("separate","analytic","irls","initial",*TRAINED,*TESTS)
PARTS=tuple(SCENES[i::5]for i in range(5))
assert len(set(NAMES))==len(NAMES)==40


def require():
    gate=json.loads((ROOT/"receipts/joint_pose.json").read_text())
    assert set(gate["done"])=={f"{n}_{k}"for k in KINDS for n in SEEDS} and not gate["failed"]
    for key,h in gate["done"].items():
        f=ROOT/"receipts"/("joint_pose_"+key+".json")
        assert h==sha(f)
        receipt=json.loads(f.read_text())
        assert receipt["exit"]==0
        for rel,expected in receipt["outputs"].items():
            assert expected==sha(ROOT/rel)


def models():
    for key in ("separate","analytic","irls"):
        yield key,None,"live"
    yield "initial",new_model("joint",11).eval(),"live"
    for n in SEEDS:
        for k in KINDS:
            yield f"{k}_{n}",load(k,n),"live"
    net=load("joint",11)
    for name in TESTS:
        net.solver.cycles=12 if name=="longer"else 3
        yield name,net,name if name not in ("longer","repeat")else"live"


def five_steps(p):
    j,r=p["j"],p["r"]
    xi=j.new_zeros((len(j),6))
    regular=10.*torch.eye(6,device=j.device,dtype=j.dtype)
    for _ in range(5):
        residual=r-(j@xi.unsqueeze(-1)).squeeze(-1)
        w=1./(1.+(residual/1.5).square())
        jt=j.transpose(1,2)*w[:,None]
        xi=torch.linalg.solve(jt@j+regular,jt@r.unsqueeze(-1)).squeeze(-1)
    return xi


def apply(name,net,variant,case):
    p=case["packet"]
    if name=="separate":
        return (case["a"],case["b"]),case["pose"],None
    if name in ("analytic","irls"):
        if name=="analytic":
            x=robust(p["r"],p["j"],p["camera"],len(case["pose"]))
            pose=pose_step(case["pose"],x)
        else:
            pose=correct(case,five_steps(p))
        return (case["a"],moved(case,pose)),pose,None
    fields,pose,_,stat=net(case,variant=variant)
    assert len(stat)==2*len(p["x"])and torch.isfinite(stat).all()
    assert torch.isfinite(pose).all()
    return fields,pose,stat


def validate_motion(record,pose,field):
    rv=pose[record["owner"]]
    original=((field[:,:3]-rv[:,:3,3])[:,None,:]@rv[:,:3,:3]).squeeze(1)
    return float((original-record["centre"]).abs().max())


@torch.no_grad()
def build(part):
    init()
    scenes=PARTS[part]
    records={s:fetch(s)for s in scenes}
    ledgers={(s,k):[]for s in scenes for k in MODES}
    poses={key:{}for key in ledgers}
    values={s:[]for s in scenes}
    for s,m in ledgers:
        (DEST/s/m).mkdir(parents=True,exist_ok=False)
    for name,net,variant in models():
        for s in scenes:
            start=records[s][0]["pose"]
            reference=None
            for mode,case in zip(MODES,records[s],strict=True):
                fields,pose,stats=apply(name,net,variant,case)
                if reference is None:
                    reference=pose
                distance,angle=relative(start,pose)
                delta,rotation=relative(case["pose"],pose)
                response,change=relative(reference,pose)
                identity=validate_motion(case,pose,fields[1])
                if name!="omit_owner":
                    assert identity<.0001,(s,name,identity)
                raw=pack(*(g.cpu().numpy()for g in fields))
                expected=148+20*(len(case["a"])+len(case["b"]))
                ledgers[s,mode].append(store(DEST/s/mode,name,raw,expected))
                poses[s,mode][name]=pose.cpu().numpy()
                values[s].append(dict(scene=s,condition=mode,arm=name,cameras=len(start),
                     active=len(case["packet"]["x"]),points=sum(len(g)for g in fields),
                     translation_mm=distance,rotation_mrad=angle,increment_mm=delta,increment_mrad=rotation,
                     response_mm=response,response_mrad=change,source_max_m=identity,
                     remaining=float(stats[:,0].mean())if stats is not None else 0.,
                     maximum=float(stats[:,0].max())if stats is not None else 0.,
                     bias=float(stats[:,1].mean())if stats is not None else 0.))
        print(name,len(scenes),flush=True)
    for s in scenes:
        for mode in MODES:
            out=DEST/s/mode
            assert tuple(r["arm"]for r in ledgers[s,mode])==NAMES
            np.savez(out/"trajectory.npz",**poses[s,mode])
            atomic(out/"sealed.json",ledgers[s,mode])
        save("joint_motion_"+s,values[s])


@torch.inference_mode()
def grade(s):
    from experiments import v8_panel,v7_unseal
    init()
    if s in SITES:
        compact=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        compact=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    reference,=[q for q in read(ROOT/"results/residual_score.csv")if q["scene"]==s and q["arm"]=="compact"]
    output=[]
    for mode in MODES:
        fields=[compact]+[(a,tuple(gpu(v)for v in parts(buf)),"mix_rgb")
                          for a,buf in reopen(DEST/s/mode,NAMES)]
        if s in SITES:
            base=DEST/"queries"/s/mode
            (base/"results").mkdir(exist_ok=False,parents=True)
            with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=base),patch.object(v8_panel,"probes",v7_unseal.probes):
                rows=v8_panel.score(s,fields)
            manifest,=[r for r in read(V7/"results/fresh_queries.csv")if r["scene"]==s]
            assert manifest["hash"]==json.loads((base/"results"/(s+".json")).read_text())["hash"]
        else:
            rows=v8_panel.score(s,fields)
            v8_panel.validate(s,rows)
        for k in ("ok10","ok2","close","miss","distant","views","lost","valid","sse","r3_hit","r7_hit"):
            assert int(reference[k])==rows[0][k]
        for r in rows[1:]:
            assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
        output.extend(dict(condition=mode,**r)for r in rows)
    save("joint_motion_score_"+s,output)


def queue():
    require()
    jobs={}
    for i,scenes in enumerate(PARTS):
        targets=[]
        for s in scenes:
            for mode in MODES:
                targets.extend(f"joint_motion/{s}/{mode}/{n}.bin"for n in NAMES)
                targets.extend(f"joint_motion/{s}/{mode}/{n}"for n in ("sealed.json","trajectory.npz"))
            targets.append(f"results/joint_motion_{s}.csv")
        jobs[f"build_{i}"]=(set(),"v8_joint_maps",["make",str(i)],targets)
    dependencies=set(jobs)
    for s in SCENES:
        jobs["grade_"+s]=(dependencies,"v8_joint_maps",["score",s],[f"results/joint_motion_score_{s}.csv"])
    run("joint_motion",jobs,5)
    for tag in ("joint_motion","joint_motion_score"):
        save(tag,[v for s in SCENES for v in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="make":
        build(int(sys.argv[2]))
    elif sys.argv[1]=="score"and sys.argv[2]in SCENES:
        grade(sys.argv[2])
    else:
        raise ValueError("unknown phase")
