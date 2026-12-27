"""Audit direct ray transitions and an exact factorial on two submitted v3ah maps.

Bits 0,1,2 switch source locations/orientations, old peaks and new peaks
respectively from the message-disabled to the joint endpoint. Colours follow
the geometry endpoint; they never enter the geometry-only accounting.
"""
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import torch

from experiments.v3ah_eval import FIELDS, SEEDS, DEV, OUT as REF, read, publish, digest
from experiments.v3ag_clock import TRACKS
from experiments.v3l_score import query_list, measured, render
from experiments.v3x_export import planes
from splatgain.v3x_compact import unpack
from splatgain.v3z_edges import support
from splatgain.v3at_credit import LEVELS, classify, transitions, split

RUN = Path(os.environ["SG_RUN"])
WORK = RUN/"credit"
OUT = RUN/"results/v3at"
AREAS = ("all","edge","r3","r3_side","r7","r7_side")
RIVALS = ("blank","plain","pool","external","fixed","outside","sequential")
LEVEL_KEYS = ("good","close","far","missing","good2")
PAIR_KEYS = tuple(a+"_"+b for a in LEVELS for b in LEVELS)


def arrays(s, seed):
    path = FIELDS/s
    scores = {q["arm"]:q for q in read(REF/"scores.csv") if q["scene"]==s}
    values = {q["arm"]:q for q in read(REF/"maps.csv") if q["scene"]==s}
    assert len({(v["sensor"],v["track"],v["base_sha"],v["slots_sha"],v["old"]) for v in values.values()})==1
    cases, controls = {}, {}
    for label in ("joint",*RIVALS):
        key = "sequential" if label=="sequential" else f"{label}_{seed}"
        d = path/key
        assert digest(d/"field.sg16")==scores[key]["key"]==values[key]["map_id"]
        assert digest(d/"views.csv")==scores[key]["table"]
        assert digest(d/"applied.npy")==values[key]["poses"]
        cases[label] = unpack((d/"field.sg16").read_bytes())
        controls[label] = {int(q["index"]):q for q in read(d/"views.csv")}
    assert values[f"joint_{seed}"]["checkpoint"] == values[f"blank_{seed}"]["checkpoint"]
    assert len({x.shape for x in cases.values()})==1
    assert np.array_equal(cases["joint"][:,7:10],cases["blank"][:,7:10])
    first = int(values[f"joint_{seed}"]["old"])
    different = (cases["joint"]!=cases["blank"])
    identity = dict(scene=s,seed=seed, old_slots=first,new_slots=len(different)-first,
                    geometry=int(different[:,:7].any(1).sum()),old_peaks=int(different[:first,10].sum()),
                    new_peaks=int(different[first:,10].sum()))
    for bit in range(1,7):
        field = cases["joint" if bit&1 else "blank"].copy()
        field[:first,10] = cases["joint" if bit&2 else "blank"][:first,10]
        field[first:,10] = cases["joint" if bit&4 else "blank"][first:,10]
        cases[bit] = field
    return {a:planes(torch.from_numpy(g).cuda()) for a,g in cases.items()},controls,identity


def select(z, valid, edge):
    masks = support(z)
    return dict(all=slice(None),edge=np.flatnonzero(edge),
                **{name:np.flatnonzero(masks[r][i][valid]) for r in (3,7) for i,name in
                   enumerate((f"r{r}",f"r{r}_side"))})


def checked(status,q,rgb,obs):
    expected = (int(obs["ok10"]),int(obs["close"]),int(obs["distant"]),int(obs["miss"]))
    actual = tuple(np.bincount(status,minlength=4))
    assert expected==actual
    truth = np.rint(q.rgb*255).astype("i4")
    assert int(np.square(truth-rgb).sum(dtype="i8"))==int(obs["sse"])


@torch.inference_mode()
def evaluate(s):
    os.chdir(TRACKS["fixed"])
    query_list.cache_clear()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    cv2.setNumThreads(1)
    folder = WORK/s
    folder.mkdir(parents=True,exist_ok=True)
    identities,records,matrix,by_view = [],[],[],[]
    order = [(i,q) for i,q in query_list(s) if q.pose is not None]
    mask = {}
    for i,q in order:
        v,t,e = measured(q)
        mask[i] = v,t,select(q.depth.astype("d"),v,e)
    for seed in SEEDS:
        grids,refs,identity = arrays(s,seed)
        identities.append(identity)
        cells = defaultdict(Counter)
        pairs = defaultdict(Counter)
        for i,q in order:
            v,t,regions = mask[i]
            outcome = {}
            for label,g in grids.items():
                rgb, z = render(g,q)
                depth = z[v].astype("d")
                value = classify(t,depth)
                if label in refs:
                    checked(value,q,rgb,refs[label][i])
                    outcome[label] = value
                if isinstance(label,str) and label not in ("joint","blank"):
                    continue
                bits = {"joint":7,"blank":0}.get(label,label)
                tight = (abs(t-depth)<=.02)&(depth>0.)
                for area,ix in regions.items():
                    hist = np.bincount(value[ix],minlength=4)
                    cells[area,bits].update(dict(zip(LEVELS,map(int,hist),strict=True)))
                    cells[area,bits].update(good2=int(tight[ix].sum()))
            for arm in RIVALS:
                for area,ix in regions.items():
                    table = transitions(outcome[arm][ix],outcome["joint"][ix])
                    pairs[area,arm].update(table)
                    if area=="all" and arm=="blank":
                        by_view.append(dict(scene=s,seed=seed,index=i,**table))
        for area in AREAS:
            for k in range(8):
                group = cells[area,k]
                records.append(dict(scene=s,seed=seed,area=area,bits=k,
                                    valid=sum(group[v] for v in LEVELS),**group))
            for a in RIVALS:
                group = pairs[area,a]
                matrix.append(dict(scene=s,seed=seed,area=area,control=a,valid=sum(group.values()),**group))
        print(s,seed,len(order),len(grids),flush=True)
        del grids
    for name,rows in (("geometry",identities),("cells",records),("changes",matrix),("views",by_view)):
        publish(folder,name,rows)


def audit(cells,changes):
    values = {(r["scene"],r["seed"],r["area"],int(r["bits"])):r for r in cells}
    pairs = {(r["scene"],r["seed"],r["area"],r["control"]):r for r in changes}
    assert len(cells)==len(values)==4*3*6*8 and len(changes)==len(pairs)==4*3*6*len(RIVALS)
    scores = {(q["scene"],q["method"],q["seed"]):q for q in read(REF/"scores.csv")}
    credit = []
    for s in DEV:
        for seed in map(str,SEEDS):
            for area in AREAS:
                cube = [values[s,seed,area,k] for k in range(8)]
                n = int(cube[0]["valid"])
                assert all(sum(int(r[k]) for k in LEVELS)==int(r["valid"])==n for r in cube)
                for a in RIVALS:
                    r = pairs[s,seed,area,a]
                    assert int(r["valid"])==n==sum(int(r[k]) for k in PAIR_KEYS)
                    for b in LEVELS:
                        assert sum(int(r[c+"_"+b]) for c in LEVELS)==int(cube[-1][b])
                        if a=="blank":
                            assert sum(int(r[b+"_"+c]) for c in LEVELS)==int(cube[0][b])
                    if area=="all":
                        x = scores[s,"joint",seed]
                        y = scores[s,a,"0" if a=="sequential" else seed]
                        g = sum(int(r[c+"_good"]) for c in LEVELS[1:])
                        h = sum(int(r["good_"+c]) for c in LEVELS[1:])
                        assert g-h==int(x["net"])-int(y["net"])
                for key in LEVEL_KEYS:
                    r = split({k:int(t[key]) for k,t in enumerate(cube)})
                    credit.append(dict(scene=s,seed=seed,area=area,field=key,valid=n,**r))
    return credit


def collect():
    OUT.mkdir(exist_ok=True,parents=True)
    blocks = {k:[r for s in DEV for r in read(WORK/s/(k+".csv"))] for k in
              ("cells","geometry","changes","views")}
    assert len(blocks["views"])==243 and len(blocks["geometry"])==12
    credit = audit(blocks["cells"],blocks["changes"])
    for key,rows in blocks.items():
        publish(OUT,key,rows)
    publish(OUT,"credit",credit)
    print("verified",len(credit),"factor contrasts",len(blocks["views"])*14,"readouts",flush=True)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect":
        collect()
    else:
        assert sys.argv[1] in DEV
        evaluate(sys.argv[1])
