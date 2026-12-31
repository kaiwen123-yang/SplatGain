"""Is the lack of repeated thin profiles explained by registration to the wrong pixels?"""
from itertools import islice
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import probes,geometry
from experiments.v8_grade import cameras
from experiments.v8_store import gpu,init
from experiments.v9_witness import CASES,SYNTH,LAPS,inputs,sources
from splatgain.v9_observation import neighbours
from splatgain.v9_shift import module,project,shifts,reduce,RADII

SRC=Path(__file__).resolve().parents[1]/"src/splatgain/native/v9_shift.cu"
LIB=ROOT/"v9/native/shift.so"
RANGES=("all","near","middle","far")
RULES=("centre","one","two","both")


def compile_to(path):
    assert not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["nvcc","-std=c++17","-arch=sm_120","-O3","-shared","-Xcompiler","-fPIC",
                    str(SRC),"-o",str(path)],check=True)


def clock(s,t):
    from experiments.v8_joint_truth import tracks
    from experiments.v3ad_sensor import source_folder
    from splatgain.v3.tum import pairs,poses,role
    actual,stamps,rgb=tracks(s)
    assert np.allclose(actual,t.cpu().numpy(),atol=1.e-8,rtol=0.)
    root=source_folder(s,4)
    obs=pairs(root)[0]
    depth=poses(root,[v[1]for v in obs])
    queries=[i for i,r in enumerate(obs)if role(i,40)=="query" and r[0]in rgb]
    ids={r[0]:i for i,r in enumerate(obs)}
    write=[ids[a]for a in stamps]
    assert not set(queries)&set(write)
    def group(ix):
        valid=[]
        values=[]
        for i in ix:
            a,b,_=obs[i]
            if a in rgb and b in depth:
                values.append(np.stack((rgb[a],depth[b])))
                valid.append(True)
            else:
                values.append(np.tile(np.eye(4),(2,1,1)))
                valid.append(False)
        return gpu(np.stack(values),torch.double),gpu(valid,torch.bool)
    x,seen=group(write)
    y,known=group(queries)
    return torch.linalg.inv(x),seen,y,known


def levels(triples):
    _,ids,n,d=triples
    distance=d.new_zeros(n)
    distance.scatter_(0,ids,d[:,1])
    return torch.stack((torch.ones_like(distance,dtype=torch.bool),distance<2.,
                        (distance>=2.)&(distance<4.),distance>=4.),0).float()


def evaluate(triples,k,rows,depth,labels,fn,bias):
    ids,inv,n,truth=triples
    pos,z=project(ids,truth,k,480,640,rows)
    flags=shifts(pos,z,depth,fn,bias)
    return reduce(flags,inv,n,labels)


def conditions(s):
    if s in TUM:
        return ("registered","shifted24","common","mocap_rgb","mocap_depth")
    if s in LAPS:
        return ("registered","shifted24","previous","adjacent")
    return ("registered","shifted24")


@torch.inference_mode()
def measure(s,publish=True,lib=LIB,limit=None):
    init()
    assert s in CASES and not (publish and limit)
    from experiments.v7_prior_pose import measurements
    fn=module(lib)
    t,k,z,label=sources(s)
    inv=torch.linalg.inv(t)
    if s in TUM:
        supplied,known,query,usable=clock(s,t)
    if s in LAPS:
        refs,previous=cameras(s[-1])
        unseen=measurements(int(s[-1]),[int(i)-j for i in refs["order"][refs["valid"]]for j in (1,4)])
    iterator=inputs(s,640)[2]if s in SYNTH else iter(probes(s))
    rows={}
    views=0
    ready={name:0 for name in conditions(s)}
    count={name:0 for name in conditions(s)}
    radii=label.new_tensor(RADII)
    for frame in islice(iterator,limit):
        ctx=geometry([frame])
        ok=not bool(ctx[-1][0])
        target=gpu(frame[0]if ok else np.eye(4),torch.double)
        chosen=neighbours(target,t,label,6)
        obs=z[chosen].double()*(.001 if s in LAPS else .0002)
        reference=inv[chosen]@target
        pairs=label[chosen]
        versions={"registered":(reference,obs,pairs,0),"shifted24":(reference,obs,pairs,24)}
        if s in TUM:
            subset=known[chosen]
            select=chosen[subset]
            d=obs[subset]
            flags=label[select]
            versions["common"]=(reference[subset],d,flags,0)
            for j,name in enumerate(("mocap_rgb","mocap_depth")):
                versions[name]=(supplied[select,j]@query[views,j],d,flags,0)
        if s in LAPS:
            if ok:
                assert np.allclose(refs["baseline"][views],frame[0],atol=1.e-8,rtol=0.)
                recent=gpu(np.stack([refs[key][views]for key in ("previous","earlier")]),torch.double)
                d=gpu(np.stack((next(unseen),next(unseen))),torch.double)
                versions["adjacent"]=(torch.linalg.inv(recent)@target,(d*1000.).round()*.001,label.new_tensor([0,1]),0)
                versions["previous"]=(inv[chosen]@gpu(previous[views],torch.double),obs,pairs,0)
            else:
                versions["previous"]=versions["adjacent"]=versions["registered"]
        for name in conditions(s):
            view,d,flags,bias=versions[name]
            use=ok and len(view)>0
            if s in TUM and name in ("common","mocap_rgb","mocap_depth"):
                use=use and bool(usable[views])
            if use:
                ready[name]+=1
                count[name]+=len(view)
            for r in (3,7):
                line=ctx[6]["r"+str(r)]
                group=levels(line)
                if use:
                    values=evaluate(line,k,view,d,flags,fn,bias)
                    tests=values[:,None]<=radii[None,:,None,None]
                    observed=group@tests.reshape(len(values),32).float()
                else:
                    observed=group.new_zeros((len(group),32))
                total=group.sum(1,keepdim=True)
                batch=torch.cat((total,total*int(use),observed),1).double()
                rows.setdefault((name,r),torch.zeros_like(batch))
                rows[name,r]+=batch
        views+=1
    if s in TUM and not limit:
        assert views==len(query)
    if s in LAPS and not limit:
        assert next(unseen,None)is None and views==len(refs["order"])
    summary=[]
    for (mode,r),value in rows.items():
        for tag,step in zip(RANGES,value.cpu().numpy().astype("i8"),strict=True):
            for j,rad in enumerate(RADII):
                for b,cm in enumerate((10,2)):
                    a=2+8*j+4*b
                    summary.append(dict(scene=s,pose=mode,radius=r,band=tag,px=rad,cm=cm,views=views,
                          ready=ready[mode],cameras=count[mode],total=step[0],active=step[1],
                          **dict(zip(RULES,step[a:a+4],strict=True))))
    if not limit:
        prior=read(ROOT/f"results/v9_observed_{s}.csv")
        for x in summary:
            if x["pose"]in ("registered","adjacent")and x["band"]=="all"and x["px"]==0:
                src="write"if x["pose"]=="registered"else"adjacent"
                q=[v for v in prior if v["source"]==src and int(v["radius"])==x["radius"]and
                   v["arm"]=="unchanged"and int(v["cm"])==x["cm"]and v["reader"]=="expected"]
                by={v["sample"]:int(v["centres"])for v in q}
                assert by["all"]==x["total"]
                assert by["all"]-by["absent_pose"]-by["no_centre"]==x["centre"]
                assert by["one_view"]+by["repeated"]+by["both_sets"]==x["one"]
                assert by["repeated"]+by["both_sets"]==x["two"]and by["both_sets"]==x["both"]
    if publish:
        save("v9_shifts_"+s,summary)
    print(s,len(summary),views,ready,flush=True)
    return summary


def verify_module():
    assert LIB.is_file() and torch.cuda.is_available()
    test=Path(__file__).resolve().parents[1]/"tests/test_v9_shift.py"
    result=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-p",test.name,"-v"],
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(result.stdout,flush=True)
    result.check_returncode()
    assert "Ran 3 tests"in result.stdout and "skipped"not in result.stdout
    atomic(LIB.with_suffix(".json"),dict(source=sha(SRC),binary=sha(LIB),check=sha(test),tests=3))


def queue():
    assert (ROOT/"receipts/v9_observed.exit").read_text().strip()=="0"
    jobs={"compile":(set(),"v9_shifts",["compile"],["v9/native/shift.so"]),
          "validate":({"compile"},"v9_shifts",["validate"],["v9/native/shift.json"])}
    for s in CASES:
        jobs[s]=({"validate"},"v9_shifts",[s],[f"results/v9_shifts_{s}.csv"])
    run("v9_shifts",jobs,4)
    save("v9_shifts",[r for s in CASES for r in read(ROOT/f"results/v9_shifts_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:] == ["compile"]:
        compile_to(LIB)
    elif sys.argv[1:]==["validate"]:
        verify_module()
    else:
        _,s=sys.argv
        measure(s)
