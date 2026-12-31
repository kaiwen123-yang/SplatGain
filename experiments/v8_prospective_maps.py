"""Register every field and checkpoint before accessing the six prospective query sets."""
from concurrent.futures import Future
import json
import os
import struct
import sys
from unittest.mock import patch
import cv2
import torch
import numpy as np

from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import init,gpu,store,parts
from experiments.v8_prospective import SCENES,STUDY
from experiments.v8_prospective_input import INPUT,get,reference_input
from experiments.v8_native import NATIVE,verify
from experiments.v8_condition_color import paint
from experiments.v8_protected_release import NAME as BUNDLE,audit
from experiments.v8_residual_map import OLD,CURRENT,light,require_models
from experiments.v8_refit import load as prior
from experiments.v8_residual_train import load
from experiments.v8_optimize import serialize
from experiments import v7_external
from splatgain.v7_stream import digest
from splatgain.v8_pipeline import seed
from splatgain.v8_deploy import observations,K
from splatgain.v8_condition import condition
from splatgain.v8_finish import sealed
from splatgain.v8_adjoint import transport
from splatgain.v8_residual import ProtectedEditor
from splatgain.v8_weights import load_weights
from splatgain.v3x_compact import unpack

HOME=STUDY/"maps"
GO=STUDY/"comparison"
ARMS=("separate",*OLD,*CURRENT)
assert len(ARMS)==37 and len(set(ARMS))==37


def weight(arm):
    key,n=arm.rsplit("_",1)
    if arm=="odds_11":
        return ROOT/"release"/BUNDLE
    if key.startswith("prior_"):
        return ROOT/"refit"/key[6:]/n/"model.pt"
    return ROOT/"residual_fit"/key/n/"model.pt"


def network(arm):
    assert arm in ARMS and arm!="separate"
    kind,n=arm.rsplit("_",1)
    if arm=="odds_11":
        entry,=read(ROOT/"results/protected_inference.csv")
        with torch.device("meta"):
            editor=ProtectedEditor("odds")
        load_weights(editor,weight(arm),entry["sha256"])
        editor=editor.cuda().eval()
    elif kind.startswith("prior_"):
        editor=prior(kind[6:],int(n))
    else:
        editor=load(kind,int(n))
    return light(editor)


def external(s):
    assert get(s)["valid"]
    cv2.setNumThreads(1)
    with patch.multiple(v7_external,HERE=STUDY,OUT=GO,source=reference_input):
        v7_external.build(s)


def artifact(s):
    with patch.object(v7_external,"OUT",GO):
        return v7_external.artifact(s)


@torch.no_grad()
def build(s):
    init()
    rec=get(s)
    assert rec["valid"]
    d=INPUT/s
    done=Future()
    done.set_result((d,NATIVE,rec["writes"],0.))
    src,metadata=seed(done)
    for k in ("camera","sensor","registration","writes"):
        assert rec[k]==metadata[k]
    t,c,z=observations(src)
    initial=unpack((d/"seed.sg16").read_bytes())
    guarded,packet=condition(initial,c,z,K,t,NATIVE/"guard.so",threads=4)
    from splatgain.v5_wire import decode
    pair=tuple(gpu(decode(v))for v in guarded)
    colors=transport(pair,gpu(t),K,gpu(z.astype("f")*.2),gpu(c,torch.uint8),
                     NATIVE/"adjoint.so",anchored=True,batch=2)
    a,b=(sealed(buf,g.cpu().numpy(),color=True)for buf,g in zip(guarded,colors,strict=True))
    raw=struct.pack("<I",len(a))+a+b
    pair=tuple(gpu(v)for v in parts(raw))
    packet=paint(packet,pair)
    folder=HOME/s
    folder.mkdir(parents=True,exist_ok=False)
    ledger=[store(folder,"separate",raw,len(raw))]
    diagnostics=[]
    for arm in ARMS[1:]:
        model=network(arm)
        fields,_,_=model(pair,packet,chunk=32)
        out=serialize(raw,[g.cpu().numpy()for g in fields])
        if hasattr(model,"summary"):
            v=model.summary()[:,0]
            assert len(v)==2*len(packet["x"])and torch.isfinite(v).all()
            peak=float(v.max())
            over=int((v>.001).sum())
        else:
            peak=over=0
        diagnostics.append(dict(scene=s,arm=arm,groups=len(packet["x"]),max_error=peak,above=over))
        ledger.append(store(folder,arm,out,len(raw)))
        del model
        print(s,arm,flush=True)
    assert [r["arm"]for r in ledger]==list(ARMS)
    atomic(folder/"sealed.json",ledger)
    save("prospective_detail_"+s,diagnostics)


def manifest():
    rows=[]
    for s in SCENES:
        source=get(s)
        info={k:source[k]for k in ("scene","planned","writes","complete","camera","sensor")}
        if not source["valid"]:
            rows.append(dict(**info,arm="unavailable",valid=0,bytes=0,field="",weights=""))
            continue
        path=INPUT/s/"seed.sg16"
        rows.append(dict(**info,arm="compact",valid=1,bytes=path.stat().st_size,field=sha(path),weights=""))
        record=json.loads((HOME/s/"sealed.json").read_text())
        assert [r["arm"]for r in record]==list(ARMS)
        for r in record:
            arm=r["arm"]
            f=HOME/s/(arm+".bin")
            assert r["field"]==sha(f) and r["size"]==f.stat().st_size
            rows.append(dict(**info,arm=arm,valid=1,bytes=r["size"],field=r["field"],
                             weights=""if arm=="separate"else digest(weight(arm))))
        p=artifact(s)
        go=json.loads((GO/"runs"/s/"receipt.json").read_text())
        assert all(go[k]==source[k]for k in ("scene","sensor","camera","writes"))
        rows.append(dict(**info,arm="go",valid=int(p is not None),bytes=p.stat().st_size if p else 0,
                         field=sha(p)if p else"",weights=""))
    return rows


def queue(group="prospective_maps"):
    verify()
    require_models()
    bundle,=read(ROOT/"results/protected_inference.csv")
    audit(ROOT/"release"/BUNDLE,bundle)
    assert bundle["sha256"]=="8f0fc69aa22a1fc9f16d6657b20a80f94afdb801851771a9fce758d0ec2953df"
    ready=[s for s in SCENES if get(s)["valid"]]
    assert ready
    jobs={}
    for s in ready:
        jobs["go_"+s]=(set(),"v8_prospective_maps",["go",s],
                       [f"prospective/comparison/runs/{s}/receipt.json"])
        outputs=[f"prospective/maps/{s}/{a}.bin"for a in ARMS]
        outputs.extend([f"prospective/inputs/{s}/seed.sg16",f"prospective/maps/{s}/sealed.json",
                        f"results/prospective_detail_{s}.csv"])
        jobs["map_"+s]=(set(),"v8_prospective_maps",["make",s],outputs)
    run(group,jobs,3)
    save("prospective_manifest",manifest())
    save("prospective_control",[json.loads((GO/"runs"/s/"receipt.json").read_text())for s in ready])
    save("prospective_detail",[r for s in ready for r in read(ROOT/f"results/prospective_detail_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1:]==["--resume"]:
        queue("transfer_maps")
    else:
        job,scene=sys.argv[1:]
        assert scene in SCENES
        {"go":external,"make":build}[job](scene)
