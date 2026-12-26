"""Cross proposal geometry and birth pose in a non-resetting map, with two damping checks."""
from pathlib import Path
from unittest.mock import patch
from statistics import mean
import sys
import torch
import cv2

from experiments import v3z_stream as stream
from experiments.v3z_protocol import OUT,PUB,DEV,policy,read,publish,digest
from splatgain.v3z_actions import STEP
from splatgain.v3z_schur import system,solve

COLUMNS = ("initial_at0","initial_at1","initial_at2","recast_at0","recast_at1","recast_at2","tether","quarter")
ROOT = OUT/"attribution"


def selected(state,P,updated,Q,bank,arm,k):
    assert not k and not bank
    x,a = policy(state,P,"uncoupled")
    y,b = policy(updated,Q,"uncoupled")
    if arm=="tether":
        # Keep the original damping centre by penalizing x0 + correction.
        p = system(Q[0][None],coupled=False)
        step = x.new_tensor(STEP)
        t,r = (x*step).split(3)
        used = torch.cat((t*torch.rsqrt(1.+t.square().sum()/.10**2),
                          r*torch.rsqrt(1.+r.square().sum()/.06**2)))/step
        f = p["f"]-45.*used
        free = torch.linalg.solve_ex(p["H"],f[...,None],check_errors=False)[0][...,0]
        p = dict(p,free=free,s=p["d"]-(p["U"]@free[...,None]).view_as(p["d"]))
        delta,q = solve(p)
        return updated,Q,delta[0],q[0]
    if arm=="quarter":
        return state,P,.25*x,a
    if arm not in COLUMNS:
        raise ValueError(arm)
    # Candidate updates use the chosen correspondence. World-space changes are
    # precomputed. Only the camera used to emit new geometry is varied here.
    strength = int(arm[-1])
    new_state,new_camera = ((state,0.*x),(state,x),(updated,y))[strength]
    return new_state,(P if arm.startswith("initial") else Q),new_camera,(a if arm.startswith("initial") else b)


def version():
    return digest(Path(__file__))+":"+digest(Path(stream.__file__))


def run(s):
    variants = [(a,0) for a in COLUMNS]
    with patch.multiple(stream,ROOT=ROOT,deploy=selected,BASELINES=COLUMNS,ANALYTIC=variants,version=version):
        if s=="collect":
            dst = PUB/"drift"
            dst.mkdir(exist_ok=True,parents=True)
            with patch.object(stream,"PUB",dst):
                stream.collect("analytic")
            rows = read(dst/"continuous_analytic.csv")
            old = read(PUB/"continuous_analytic.csv")
            repeated = []
            for r in rows:
                a = r["arm"]
                if a not in ("initial_at1","recast_at2"):
                    continue
                src = "first_sequential" if a=="initial_at1" else "sequential"
                q, = [v for v in old if v["arm"]==src and v["scene"]==r["scene"] and v["color"]==r["color"]]
                diff = float(r["ok10_pct"])-float(q["ok10_pct"])
                assert q["valid"]==r["valid"] and q["views"]==r["views"]
                repeated.append(dict(scene=r["scene"],color=r["color"],arm=a,base=src,
                                delta_pp=diff,delta_points=int(r["points"])-int(q["points"])))
            assert len(repeated)==16
            publish(dst,"repeated",repeated)
            print("repeat",max(abs(x["delta_pp"]) for x in repeated),flush=True)
        else:
            stream.pipeline(s,"analytic")


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    run(sys.argv[1])
