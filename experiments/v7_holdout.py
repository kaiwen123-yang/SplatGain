"""Commit a fixed set of maps on six new sequences before any depth or RGB test read."""
import json
import os
import sys
import cv2
import numpy as np
import torch
from experiments.v7_sources import HERE,NAMES,SCENES,source,read_stream
from experiments.v7_map import ROOT,V6,sha,atomic,run,read,emit,setup
from experiments.v7_anchor import restore
from experiments.v7_layered import MIX,SEEDS,propose
from experiments.v7_protect import materials,infer,finish
from experiments.v7_flow import edges
from experiments.v7_fast import get_signals,build,detail
from splatgain.v7_register import reference
from splatgain.v7_observe import packet
from splatgain.v7_coverage import adjust
from splatgain.v7_rgb import correct
from splatgain.v5_wire import encode,decode

BASE=tuple(f"{k}_{j}"for j in SEEDS for k in MIX)
TESTS=("fixed","retain","nobirth","mute","neutral","blank")
ARMS=("v6","geometry",*BASE,*TESTS,"links","light","adaptive")
DEST=HERE/"panel"


def previous(c,z,k,T,g):
    """Rebuild the previous v6 direct two-confirmation condition on the same sensor stream."""
    from experiments.v6_data import prepare
    from splatgain.v6_relation import RelationUpdate
    from splatgain.v6_budget import evidence,decide
    from splatgain.v6_section import sample,restrict
    b=prepare(c,z,k,T,g)
    d=V6/"model/aligned_11"
    rec=json.loads((d/"receipt.json").read_text())
    assert sha(d/"net.pt")==rec["weights"]
    net=RelationUpdate()
    net.load_state_dict(torch.load(d/"net.pt",weights_only=True,map_location="cpu",mmap=True))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        f,*_=net.cuda().eval()(b)
    n=len(g)
    active=torch.cat([f[:n],f[n:][f[n:,10]*255>.5]])
    base=b["field"]
    out=decide(base,active,evidence(base,z,k,T),evidence(active,z,k,T),"safe")
    keep=torch.cat([out[:n],out[n:][out[n:,10]*255>.5]])
    x=torch.tensor(decode(encode(keep.cpu().numpy())),device="cuda")
    extra,flank=sample(c,z,k,T,confirm=2)
    return torch.cat([restrict(x,evidence(x,flank,k,T),1.3),extra]),rec["weights"]


def reliable(signals):
    # Require distributed, mutually consistent motion support before any offline refit.
    return bool(((signals[:,6]>.18).float().mean()>.75)&(signals[:,9].median()<.25))


@torch.inference_mode()
def write(s):
    setup()
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.27)
    c,z,k,T,g=source(s)
    d=DEST/"maps"/s
    d.mkdir(parents=True,exist_ok=True)
    rows=[]
    def put(a,x,h="none",iterations=0):
        f=d/(a+".sgx")
        f.write_bytes(encode(x.cpu().numpy()))
        assert len(decode(f.read_bytes()))==len(x)
        rows.append(dict(scene=s,arm=a,field=sha(f),model=h,points=len(x),size=f.stat().st_size,refit=iterations))
        print(s,a,len(x),iterations)
    with torch.inference_mode():
        earlier,h=previous(c,z,k,T,g)
        put("v6",earlier,h)
        del earlier
        e=edges(c,z,k)
        phot=reference(c,z,k,T,g)
        full=get_signals(T,e,phot)
        s0=HERE/"inputs"/s/"tracker/mav0"
        links=e if s in SCENES else read_stream(s0)[4]
        fast=get_signals(T,links,np.zeros_like(phot))
        b=packet(c,z,k,T,g)
        b["signals"]=torch.tensor(full,device="cuda")
        pair,reserve,common=materials(c,z,k,T,b)
        put("geometry",finish(b["g"],b,k,T,pair,common))
        for a in BASE:
            name,seed=a.split("_")
            net,h=restore(name,int(seed))
            for flag in (("live",*TESTS)if a=="joint_11"else ("live",)):
                state=infer(net,b,flag,(c,z,k,T),pair,reserve)
                p=adjust(*state,veto=True)
                f=finish(p,b,k,T,pair,common)
                put(a if flag=="live"else flag,f,h)
                del state,p,f
            del net
        high=reliable(b["signals"])
        net,h=restore("joint",11)
        b["signals"]=torch.tensor(fast,device="cuda")
        out=propose(net,b,"live")
        for a,cap,rate in (("links",2500,1),("light",1152,4)):
            extra,flank=detail(c,z,k,T,pair,cap)
            f=build(b,out,c,z,k,T,pair,extra,flank,rate=rate)
            f[:,11:]=(f[:,11:]+.8*correct(f,b["g"],k,T,pair)).clamp(0,1)
            put(a,f,h)
        del net,b,out,f,extra,flank,pair,reserve,common
    mat=decode((d/"joint_11.sgx").read_bytes())
    if high:
        from splatgain.v7_boundary import propose as expand,fit
        with torch.inference_mode(False),torch.enable_grad():
            y=torch.tensor(mat,device="cuda")
            added,_=expand(c,z,k,T,y)
            v=torch.cat([y,added])
            _,refined,_=fit(v,c,z,k,T,"balanced",(24,))[0]
            put("adaptive",refined,h,24)
    else:
        # Preserve the chosen field byte-for-byte, including quaternion quantization.
        f=d/"adaptive.sgx"
        f.write_bytes((d/"joint_11.sgx").read_bytes())
        rows.append(dict(scene=s,arm="adaptive",field=sha(f),model=h,points=len(mat),size=f.stat().st_size,refit=0))
    index={q["arm"]:q for q in rows}
    assert len(index)==len(rows)==len(ARMS)
    atomic(d/"sealed.json",[index[a]for a in ARMS])


def seal():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"fresh",6)
    verify_group(ROOT,"transfergo",6)
    records=[]
    for s in NAMES:
        go=json.loads((HERE/"comparison/runs"/s/"receipt.json").read_text())
        assert go["valid"] and go["exact"] and go["paired"]==go["writes"]==go["keyframes"]
        d=DEST/"maps"/s
        rec=json.loads((d/"sealed.json").read_text())
        assert tuple(q["arm"]for q in rec)==ARMS
        assert all(sha(d/(q["arm"]+".sgx"))==q["field"]for q in rec)
        records+=rec
    emit.save("fresh_fields",records)


def queue():
    jobs={s:(set(),"v7_holdout",[s],[f"fresh/panel/maps/{s}/sealed.json"])for s in NAMES}
    jobs["seal"]=(set(jobs),"v7_holdout",["seal"],["results/fresh_fields.csv"])
    run("newmaps",jobs,3)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="seal":
        seal()
    else:
        write(sys.argv[1])
