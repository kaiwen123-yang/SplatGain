"""Pose hypotheses from non-query captures only. The frozen map never changes."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import time
import sys
import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lz4.frame import decompress
from experiments.v3q_loop import ROOT as PRIOR,LINK
from experiments.v3k_graph import Lap,localize
from experiments.v3j_protocol import LAPS,lap,queries,keep,verify
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from splatgain.v3i_fusion import pose_cost
from splatgain.v3w_direct import stats,pyramid,left_increment

ROOT = Path(os.environ["BASE"])/"scene_pose"
COR = Path(os.environ["COR"])
PUB = Path(__file__).resolve().parents[1]/"results/v3aa"
VERSIONS = ("original","single","cross")


def estimate(first,second,initial):
    T = initial.copy()
    for source,reference in zip(first,second,strict=True):
        for _ in range(5):
            result = stats(source,reference,T)
            if result is None:
                return None
            H,g,amount,count = result
            if amount<35:
                return None
            D = np.diag([1.,1.,1.,.5,.5,.5])
            M = D@H@D
            lam = max(10.,np.linalg.eigvalsh(M)[-1]*1.e-5)
            step = D@np.linalg.solve(M+np.eye(6)*lam,D@g)
            step /= max(1.,np.linalg.norm(step[:3])/.045,np.linalg.norm(step[3:])/.035)
            T = left_increment(step)@T
            if np.linalg.norm(step)<4.e-5:
                break
    delta = np.linalg.solve(initial,T)
    if np.linalg.norm(delta[:3,3])>.38 or Rotation.from_matrix(delta[:3,:3]).magnitude()>.16:
        return None
    return T


def measure(a,b,T):
    row = stats(a[-1],b[-1],T,review=True)
    if row is None:
        return 0.
    return row["overlap"]*np.exp(-.6*row["score"])


def decision(single,previous,has_temporal):
    """Per-lap average quality at the proposed pose. Original is always row zero."""
    if single.ndim!=2 or single.shape[1]!=2 or previous.shape!=single.shape or not len(single):
        raise ValueError("need quality for the same two retained laps")
    one = int(single.mean(1).argmax())
    if single[one].mean()<single[0].mean()+.002:
        one = 0
    if not has_temporal:
        return one,0
    gain = np.hstack((single-single[:1],previous-previous[:1]))
    safe = (gain.min(1)>=-.002)&(gain.mean(1)>.003)
    ranking = np.where(safe,gain.mean(1),0.)
    return one,int(ranking.argmax())


def run(n):
    start = time.monotonic()
    base = COR/"paths"
    f = base/str(n)
    other = base/str(next(a for a in LAPS if a!=n))
    meta,rows = verify(f)
    K = np.load(f/"K.npy")
    expected = {int(x["id"]):x["sha"] for x in rows}
    held = {int(x["id"]):x["sha"] for x in read(other/"list.csv") if lap(int(x["id"]))==n}
    assert set(expected)==set(keep(n)) and not set(expected)&set(held)
    assert all(k%8!=4 for k in held)
    with np.load(f/"track.npz") as z:
        source = dict(zip(z["ids"],z["poses"],strict=True))
    assert set(source)==set(expected)
    target = Lap(PRIOR/"odom",other/"frames",K,n)
    retained = [Lap(PRIOR/"odom",f/"frames",K,i,mode="dense") for i in LAPS if i!=n]
    ns = np.load(Path(os.environ["LAST"])/"corridor/indoor_retry_1219/eval_ns.npy")
    graph,_,trace = localize(target,retained,source,LINK,ns,n,include_sensors=True)
    original = np.load(f/"queries.npy")
    saved = np.load(f/"graph.npy")
    assert np.allclose(graph,saved,atol=1.e-7,rtol=0.,equal_nan=True)
    assert np.array_equal(np.isfinite(graph),np.isfinite(original))
    assert all(i%8!=4 for i in trace)
    ids = np.array([i for i in source if i%8==3])
    which = np.array([lap(i) for i in ids])
    cams = np.stack([source[i] for i in ids])
    inverse = np.linalg.inv(cams)
    @lru_cache(maxsize=28)
    def sensor(i):
        assert i%8 in (0,3) and i not in queries(n)
        d,h = (other,held) if lap(i)==n else (f,expected)
        b = decompress((d/"frames"/str(i)).read_bytes())
        assert sha256(b).hexdigest()==h[i]
        rgb = np.frombuffer(b,"u1",count=921600).reshape(480,640,3).astype("f")/255.
        z = np.frombuffer(b,"<u2",offset=921600).reshape(480,640).astype("f")*.001
        return pyramid(rgb,z,K)

    values = {key:original.copy() for key in VERSIONS}
    records = []
    for j,k in enumerate(queries(n)):
        row = dict(present=int(np.isfinite(original[k]).all()),alternatives=0,testable=0,
                   single=0,cross=0,single_m=0.,cross_m=0.,single_gain=0.,cross_gain=0.)
        if row["present"]:
            assert k-1 in held and k-1 in trace
            correction = original[k]@np.linalg.inv(graph[k])
            P = correction@trace[k-1]
            request = sensor(k-1)
            distances = pose_cost(cams,P)
            chosen = []
            for item in retained:
                ix = np.flatnonzero(which==item.n)
                chosen.extend(ix[np.argsort(distances[ix],kind="stable")[:3]])
            assert len(chosen)==6 and not any(which[m]==n for m in chosen)
            references = [sensor(int(ids[i])) for i in chosen]
            options = [P]
            for m,ref in zip(chosen,references,strict=True):
                proposal = estimate(request,ref,inverse[m]@P)
                if proposal is not None:
                    options.append(cams[m]@proposal)
            row["alternatives"] = len(options)-1
            def quality(data,rho):
                return np.array([[measure(data,ref,inverse[m]@T@rho)
                         for m,ref in zip(chosen,references,strict=True)] for T in options]).reshape(-1,2,3).mean(2)
            recent = quality(request,np.eye(4))
            testable = k-4 in trace and k-4 in held
            if testable:
                test = quality(sensor(k-4),np.linalg.solve(trace[k-1],trace[k-4]))
                row["testable"] = 1
            else:
                test = np.zeros_like(recent)
            one,two = decision(recent,test,testable)
            for mode,ix in (("single",one),("cross",two)):
                if ix==0:
                    continue
                values[mode][k] = options[ix]@np.linalg.solve(P,original[k])
                row[mode] = 1
                row[mode+"_m"] = float(np.linalg.norm(options[ix][:3,3]-P[:3,3]))
                row[mode+"_gain"] = float((recent[ix]-recent[0]).mean())
        records.append(row)
        if j%45==0:
            print(n,j,len(records),sum(x["single"] for x in records),sum(x["cross"] for x in records),flush=True)
    for x in values.values():
        assert np.array_equal(np.isfinite(x),np.isfinite(original))
    assert digest(f/"track.npz")==meta["poses"]
    d = ROOT/str(n)
    d.mkdir(parents=True,exist_ok=True)
    np.savez(d/"stage.npz",**values)
    os.replace(d/"stage.npz",d/"cameras.npz")
    publish(d,"diagnostics",records)
    report = dict(fold=n,source=meta["inputs"],map_track=meta["poses"],original=digest(f/"queries.npy"),
                  held=len(records),missing=sum(1-q["present"] for q in records),
                  mask=int(np.isfinite(original[:,0,0]).sum()),elapsed_s=time.monotonic()-start,
                  cameras=digest(d/"cameras.npz"),**{k:sum(q[k] for q in records) for k in records[0]})
    publish(d,"seal",[report])
    print("closed",report,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        table = [read(ROOT/f"{i}/seal.csv")[0] for i in (1,2,3)]
        assert sum(int(r["held"]) for r in table)==1158 and sum(int(r["missing"]) for r in table)==6
        PUB.mkdir(exist_ok=True)
        publish(PUB,"relocalization",table)
    else:
        run(int(sys.argv[1]))
