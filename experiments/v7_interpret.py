"""Shared inference and field builder for the physical object and trajectory transfer panels."""
import json
import os
import sys
import torch
from experiments import v7_inner as original,v7_compmaps as photo
from experiments.v7_scanbank import HERE,data,sealed
from experiments.v7_map import setup
from experiments.v7_windows import files,WINDOWS
from experiments.v7_radiometry import additional
from experiments.v7_effects import model
from experiments.v7_owner import VALID
from experiments.v7_visits import split
from splatgain.v7_remedy import infer,reliability,deliver


def load_object(s):
    if s not in (*VALID,*data.AVAILABLE):
        raise ValueError("expected a calibration or registered held object")
    terms=original.sensor(s)
    raw,base,f,ev,rgb,d,k,T=terms
    geometry,truth=files(s,"real",False)
    assert truth is None
    augmented=additional(s,"real")
    meta=json.loads((HERE/"features"/s/"seal.json").read_text())
    parts=[meta[key]for key in ("seed","front","rear","holes")]
    agreement=reliability(base,f,parts,k,T,d,rgb,split(s,len(T)))
    assert not set(geometry)&set(augmented)
    assert geometry["id"].shape[0]==WINDOWS
    return terms,dict(geometry,**augmented),agreement


def predict(sources,family,kind,seed,variant="live",*,params=None,tiles=None):
    terms,packet,agreement=sources
    if params is None:
        mod,_=model(family)
        net,h=mod.restore(kind,seed)
    else:
        net,h=params
    r=infer(net,packet,variant=variant,tiles=tiles)
    assert r["old"].max()<len(terms[2])
    return r,h


def update(sources,r,**options):
    (raw,base,f,ev,rgb,d,k,T),packet,agree=sources
    return deliver(base,f,ev,rgb,d,k,T,r,agreement=agree,**options)


def trajectory(s,m):
    from experiments.v7_route import restore,STORE
    from experiments.v7_views import evidence
    g,f,b,ev,rgb,d,k,T=restore(s,m)
    ext,vis=evidence(s,m)
    assert not set(b)&set(ext)
    b.update(ext)
    meta=json.loads((STORE/m/s/"seal.json").read_text())
    parts=[meta[key]for key in ("base","front","rear","holes")]
    agree=reliability(g,f,parts,k,T,d,rgb,split(s,len(T)),vis)
    return (None,g,f,ev,rgb,d,k,T),b,agree


@torch.inference_mode()
def compare(family):
    setup()
    torch.cuda.set_per_process_memory_fraction(.10)
    s=VALID[1]
    sources=load_object(s)
    m,_=model(family)
    params=m.restore("joint",11)
    fresh,_=predict(sources,family,"joint",11,params=params)
    if family in ("G","H"):
        ref=(original if family=="G"else photo).predict(s,params[0])
        for key in ("match","px","old"):
            assert torch.equal(ref[key],fresh[key])
        for key in ("stats","pose",*(("confidence","stereo")if family=="H"else ())):
            delta=(ref[key].float()-fresh[key].float()).abs()
            print(family,s,key,float(delta.mean()),float(delta.max()))
            assert delta.mean()<.002 and delta.max()<.10
        if family=="G":
            assert "confidence"not in fresh
        # Compare the actual update under identical numerical predictions.
        current,used=update(sources,fresh,adaptive=False)
        expected,count=photo.update(sources[0],fresh,adjust=False)
        assert torch.equal(used,count)and current.shape==expected.shape
        print("paired fields",len(current),float((current-expected).abs().amax()))
        assert (current-expected).abs().mean()<1.e-4
    else:
        assert "restore"in fresh and "delta"in fresh
    g,totals=update(sources,fresh,directional=True,mode="landmark")
    assert g.isfinite().all()
    print("landmark",len(g),totals.tolist(),torch.cuda.max_memory_allocated())


if __name__=="__main__":
    os.umask(0o077)
    compare(sys.argv[1])
