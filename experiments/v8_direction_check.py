"""Build the optical CUDA module and verify it on the actual writing cameras without query data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import numpy as np

from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments.v8_radiance import origin,source,plain,library
from experiments.v8_store import init,gpu
from splatgain.v8_direction import native,moments,apply
from splatgain.v8_radiance import fit,collect,certify,unpack

CODE=Path(__file__).resolve().parents[1]
SRC=CODE/"src/splatgain/native"
DEST=ROOT/"view_native"
LIB=DEST/"direction.so"
SCENES=TUM+("2_flowerbouquet","lap3")
BATCH=(1,2,4)


def compile_to(p):
    assert not p.exists()
    subprocess.run(["nvcc","-arch=sm_120","-std=c++17","-O3","-Xcompiler","-fPIC","-shared",
                    str(SRC/"v8_direction.cu"),"-o",str(p)],check=True)


def build():
    DEST.mkdir(exist_ok=False,parents=True)
    compile_to(LIB)
    atomic(DEST/"code.json",dict(binary=sha(LIB),source=sha(SRC/"v8_direction.cu"),optical=sha(SRC/"v8_adjoint.cu")))


def verify():
    assert json.loads((DEST/"code.json").read_text())==dict(binary=sha(LIB),source=sha(SRC/"v8_direction.cu"),
                                                           optical=sha(SRC/"v8_adjoint.cu"))


@torch.no_grad()
def audit(s,publish=True,binary=LIB,batches=BATCH):
    init()
    if publish:
        verify()
    raw,_=origin(s)
    pair=tuple(v for v,_ in plain(raw))
    _,c,z,k,t,_,_=source(s)
    stream=gpu(t),k,gpu(z.astype("f")*.2),gpu(c,torch.uint8)
    old=torch.cat([v[:,11:14]for v in pair])
    controls=collect(pair,*stream,library(),batch=4,anchored=False)
    ref=[fit(controls,old,d)for d in (0,1,3)]
    h=native(binary)
    rows=[]
    for batch in batches:
        mat=moments(pair,*stream,h,batch)
        one=torch.cat([x.T.reshape(-1,4,7) for x in mat])
        err=(one-controls).abs()
        normalized=err/(1.+controls.abs())
        assert torch.isfinite(one).all()
        for d,(rgb,slope,upper)in zip((0,1,3),ref,strict=True):
            rebuilt=[apply(a,b,h,d)for a,b in zip(pair,mat,strict=True)]
            assert all(int(status)==0 for _,_,status in rebuilt)
            code=torch.cat([t[0]for t in rebuilt])
            gain=torch.cat([t[1]for t in rebuilt])
            if d:
                assert (gain.float().norm(dim=1)/512.<=torch.minimum(code,255-code).float()/255.+1.e-6).all()
            actual=certify(controls,old,code,gain)
            cost=actual.double().sum()
            disagreement=((rgb!=code).any(1)|(slope!=gain).flatten(1).any(1))
            distance=(rgb.int()-code.int()).abs()
            step=(slope.int()-gain.int()).abs()
            result=dict(scene=s,batch=batch,channels=d,frames=len(c),points=len(old),
                        max_moment=float(err.max()),relative_moment=float(normalized.max()),
                        changed=int(disagreement.sum()),max_colour=int(distance.max()),
                        max_slope=int(step.max())if d else 0,positive=int((actual>1.e-7).sum()),
                        upper=float(upper.double().sum()),measured=float(cost),largest=float(actual.max()))
            print(result,flush=True)
            rows.append(result)
    if publish:
        save("direction_check_"+s,rows)
    return rows


def queue():
    assert (ROOT/"receipts/radiance.exit").read_text().strip()=="0"
    jobs={"binary":(set(),"v8_direction_check",["build"],["view_native/direction.so","view_native/code.json"])}
    jobs.update({s:({"binary"},"v8_direction_check",["audit",s],[f"results/direction_check_{s}.csv"]) for s in SCENES})
    run("direction_check",jobs,3)
    save("direction_check",[r for s in SCENES for r in read(ROOT/f"results/direction_check_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1:]==["build"]:
        build()
    elif sys.argv[1]=="audit" and sys.argv[2] in SCENES:
        audit(sys.argv[2])
    else:
        raise ValueError("unknown phase")
