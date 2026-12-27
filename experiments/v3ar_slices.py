"""Explain the failure of a corrected trajectory without modifying a single closed map.

Swapping older and recent point blocks is an offline intervention. The optional
tail-frame reading uses reference poses and must never be counted as deployment.
"""
from collections import Counter
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v3ar_rebuild import (Video, REAL, END, WORK, OUT, scope, read, publish, digest, unpack, gauge)
from experiments.v3al_score import real_queries
from experiments.eth_maps import planes, draw, measured, compare

ARMS = ("known","before","adjacent")
BINS = (16,32,64)
ROOT = WORK.parent/"slices"


def membership(key):
    path = WORK/str(key)
    frames = read(path/"depth0/data.csv")
    assert len(frames)==key
    u,v = np.meshgrid(np.arange(40),np.arange(30))
    counts = []
    for t,r in enumerate(frames):
        z = cv2.imread(str(path/"depth0/data"/r["filename"]),-1)
        x,y = 4*u+(t+v)%4, 4*v+(t//4+u)%4
        raw = z[y,x]
        counts.append(int(((raw>=1500)&(raw<=40000)).sum()))
    assert all(int(r["points"])==sum(counts) for r in read(path/"fields.csv"))
    return np.array(counts)


def read_pose(orig, est):
    # Least-squares fit on each camera origin and six *oriented* points 0.7 m away.
    from splatgain.v3v_graph import rigid
    probe = np.r_[np.zeros((1,3)), np.eye(3)*.7,-np.eye(3)*.7]
    def samples(T):
        return ((T[:,:3,:3]@probe.T).transpose(0,2,1)+T[:,None,:3,3]).reshape(-1,3)
    x,y = samples(orig),samples(est)
    R,t = rigid(x,y,np.ones(len(x)))
    A = np.eye(4)
    A[:3,:3],A[:3,3] = R,t
    return A


def branch(name,left,right,cut):
    if left is None:
        g = right[cut:]
    elif right is None:
        g = left[:cut]
    else:
        g = torch.cat((left[:cut],right[cut:]))
    if not len(g):
        raise ValueError("empty segment")
    return name, planes(g), np.eye(4)


@torch.inference_mode()
def run(key):
    assert key in END[:-1]
    source = WORK/str(key)
    folder = ROOT/str(key)
    folder.mkdir(exist_ok=True,parents=True)
    g, original = {},{}
    for arm in ARMS:
        d = source/arm
        ref, = [q for q in read(OUT/"cases.csv") if q["arm"]==arm and q["cut"]==str(key)]
        assert digest(d/"field.sg16")==ref["map_id"] and digest(d/"views.csv")==ref["table"]
        g[arm] = torch.from_numpy(unpack((d/"field.sg16").read_bytes())).cuda()
        original[arm] = {int(r["index"]):r for r in read(d/"views.csv")}
    indices,truth = gauge(key,"known")
    rows = []
    assignment = membership(key)
    with scope():
        v = Video(REAL)
        try:
            queries = []
            for i,view in real_queries(v,f"sensor_{key}"):
                if view is not None:
                    T,_,z,*_ = view
                    queries.append((i,T,measured(z),z.shape))
            assert [i for i,*_ in queries]==list(original["before"])
            for width in BINS:
                if key<=width:
                    continue
                split = int(assignment[:-width].sum())
                options = []
                for arm in ARMS:
                    options.append((arm,planes(g[arm]),np.eye(4)))
                    options.append(branch(arm+"_old",g[arm],None,split))
                    options.append(branch(arm+"_recent",None,g[arm],split))
                    if arm!="known":
                        ids,P = gauge(key,arm)
                        assert indices==ids
                        registered = read_pose(truth[-width:],P[-width:])
                        options.append((arm+"_oracle_tail",planes(g[arm]),registered))
                        name,submap,_ = branch(arm+"_recent_oracle_tail",None,g[arm],split)
                        options.append((name,submap,registered))
                options.append(branch("before_then_adjacent",g["before"],g["adjacent"],split))
                options.append(branch("adjacent_then_before",g["adjacent"],g["before"],split))
                for name,model,A in options:
                    ledger = Counter()
                    for i,T,ctx,shape in queries:
                        _,z = draw(model,A@T,v.K,shape)
                        rec = compare(ctx,z,z)[0]["sg"]
                        if name in original:
                            for k in ("ok10","ok2","valid","close","distant","miss","edge10"):
                                assert int(original[name][i][k])==rec[k]
                        ledger.update(rec)
                    items = {k:ledger[k] for k in ("valid","ok10","ok2","close","distant","miss","edge10","edge")}
                    rows.append(dict(cut=key,recent=width,arm=name,views=len(queries),
                        all_points=len(g["before"]),older_points=split,
                        diagnostic=int("oracle" in name),nudge_m=float(np.linalg.norm(A[:3,3])),
                        nudge_deg=np.degrees(Rotation.from_matrix(A[:3,:3]).magnitude()),**items))
                print(key,width,len(options),len(queries),flush=True)
        finally:
            v.close()
    publish(folder,"ablation",rows)


def collect():
    rows,parts = [],[]
    for key in END[:-1]:
        data = read(ROOT/f"{key}/ablation.csv")
        for width in BINS:
            if key<=width:
                continue
            group = [r for r in data if int(r["recent"])==width]
            table = {r["arm"]:r for r in group}
            assert len(group)==len(table)==15 and len({r["valid"] for r in group})==1
            for r in group:
                assert int(r["valid"])==sum(int(r[k]) for k in ("close","ok10","distant","miss"))
            for metric in ("ok10","ok2","close","distant","miss","edge10"):
                def get(name):
                    ref = "edge" if metric=="edge10" else "valid"
                    return 100.*int(table[name][metric])/int(table[name][ref])
                a,b = get("before"),get("adjacent")
                c,d = get("adjacent_then_before"),get("before_then_adjacent")
                x,y = .5*(c-a+b-d),.5*(d-a+b-c)
                assert abs(x+y-b+a)<1.e-7
                parts.append(dict(cut=key,recent=width,metric=metric,before=a,adjacent=b,delta=b-a,
                                  old=x,late=y,interaction=b-d-c+a,
                                  before_old=get("before_old"),adjacent_old=get("adjacent_old"),
                                  before_recent=get("before_recent"),adjacent_recent=get("adjacent_recent"),
                                  before_oracle=get("before_oracle_tail"),adjacent_oracle=get("adjacent_oracle_tail"),
                                  before_recent_oracle=get("before_recent_oracle_tail"),
                                  adjacent_recent_oracle=get("adjacent_recent_oracle_tail")))
            rows.extend(group)
    assert len(rows)==23*15
    publish(OUT,"slices",rows)
    publish(OUT,"separation",parts)
    print("verified",len(rows),sum(int(q["views"]) for q in rows),"diagnostic reads",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.05)
        run(int(sys.argv[1]))
