"""Isolate pre- and post-reprojection constraints from the absolute-coordinate and norm-limit changes."""
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import cv2
import torch
import sys

from experiments import v3z_bound as base
from experiments.v3z_bound import (OUT,PUB,Profile,trust_step,replace,move,propose,shifted,STEP,equations,
                                   minimize,solve,cost,write,read,publish,digest)
from splatgain.v3z_schur import choice,curvature,ITERS,BUDGET
from splatgain.v3z_guard import mm

REGIMES = ("off_off","off_on","on_off","on_on")
PARENT = base.version


def selection(p):
    s = p["s"]
    a = torch.zeros_like(s)
    mask = choice(dict(s=s,diag=p["L"].diagonal(dim1=-1,dim2=-2)),BUDGET)
    for _ in range(ITERS):
        a = (a-(curvature(p,a)-s)/p["major"]).clamp(0.,1.)*mask
    return p["free"]-mm(p["effect"],a.flatten(1)),a


def intervene(raw,P,S,t,arm,net):
    assert net is None and arm in REGIMES
    before,after = arm.split("_")
    p = equations(P[0])
    x0 = Profile(p["H"],S,t).camera(p["f"])[0] if before=="on" else p["free"]
    initial = trust_step(x0)[0].float()
    state = replace(raw,pose=move(raw.pose,initial,limit=False))
    fresh = propose(state)
    G = shifted(fresh[0],initial/initial.new_tensor(STEP))
    q = equations(G)
    x,a = minimize(q,S,t) if after=="on" else selection(q)
    actual = trust_step(x)[0].float()
    written = (actual.double()/x.new_tensor(STEP))[None]
    delta = cost(S,t,written)
    scale = 1.+(written*t).abs().sum()
    if after=="on":
        assert (delta<=2.e-6*scale).all()
    g,T = write(state,fresh,raw.pose,actual,a[0].float())
    return g,T,float(delta),float(scale)


def version():
    return sha256((PARENT()+digest(Path(__file__))).encode()).hexdigest()


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    dst = PUB/"paired_guard"
    dst.mkdir(exist_ok=True)
    with patch.multiple(base,ROOT=OUT/"guard_pair",PUB=dst,STATIC=REGIMES,policy=intervene,version=version):
        if sys.argv[1]=="collect":
            base.collect("analytic")
            original = read(PUB/"guard_analytic.csv")
            new = read(dst/"guard_analytic.csv")
            repeats = []
            for q in new:
                if q["arm"]!="on_on":
                    continue
                a, = [r for r in original if r["arm"]=="recast" and r["scene"]==q["scene"]]
                repeats.append(dict(scene=a["scene"],delta_pp=float(q["ok10_pct"])-float(a["ok10_pct"]),
                                    delta_mm=float(q["movement_mm"])-float(a["movement_mm"])))
            assert len(repeats)==4
            publish(dst,"repeat",repeats)
            print("max drift",max(abs(x["delta_pp"]) for x in repeats),flush=True)
        else:
            base.run(sys.argv[1],"analytic")
