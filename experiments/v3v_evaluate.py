"""After seal only. Pair masks on the exact previous support and keep all failed comparisons."""
import itertools
import json
import os
from pathlib import Path
from statistics import mean
import sys

import cv2
import torch
import numpy as np

from experiments.v3v_score import (DATA, SCENES, TRAIN, OUT, SUMMARY, score, collect, metric,
                                   read, publish, query_list, measured, digest)
from experiments.v3v_train import ARMS, SEEDS
from experiments.v3u_report import locate

JOBS = [(a,k) for k in SEEDS for a in ARMS]
CONTROLS = ("fusion","go","ddd","snet","tnet","joint","pool","noregret")
STATIC = ("go","fusion","ddd")
HIST = Path(os.environ["VU"])/"run"
POP = np.array([j.bit_count() for j in range(256)],"u1")


def count(x):
    return int(POP[x].sum())


def directory(a,k,s):
    if a in ("joint","pool","noregret"):
        folder,name = HIST,a
    elif a in ARMS:
        folder,name = DATA,a
    else:
        folder,name = locate(a,k)
    return folder/f"scores/{s}/{name}_{k}"


def scene(s):
    order = [(i,q) for i,q in query_list(s) if q.pose is not None]
    packed = []
    for _,q in order:
        _,_,edge = measured(q)
        packed.append(np.stack((np.packbits(edge),np.packbits(~edge))))
    edge, interior = np.concatenate(packed,axis=1)
    valid = edge | interior
    total = count(valid)
    rows,receipt = [],[]
    for k in SEEDS:
        bank,headers = {},{}
        for a in (*CONTROLS,*ARMS):
            seed = 0 if a in STATIC else k
            root = directory(a,seed,s)
            r, = read(root/"summary.csv")
            m = np.fromfile(root/"correct.bin","u1")
            assert m.shape==valid.shape and not (m&~valid).any()
            assert int(r["valid"])==total and r["track"]==digest(DATA/f"tracks/{s}.csv")
            assert abs(100*count(m)/total-float(r["ok10_pct"]))<1.e-8
            assert len(order)==int(r["views"]) and r["queries"]==read(DATA/f"scores/{s}/anchor_0/summary.csv")[0]["queries"]
            if a in ARMS:
                meta = json.loads((DATA/f"maps/{s}/{a}_{k}/done.json").read_text())
                model, = read(DATA/f"fit/{a}_{k}/receipt.csv")
                assert model["weights"]==meta["model"] and meta["output_sha"]==r["map_sha"]
                records = read(DATA/f"maps/{s}/{a}_{k}/events.csv")
                assert sum(int(z["tail"]) for z in records)==1
                assert all(int(z["writes"])==64 and int(z["kept"])==(64 if int(z["tail"]) else 48)
                           for z in records)
                receipt.append({key:meta[key] for key in ("scene","arm","seed","output_sha","calls","switches",
                                                           "points","writes","map_bytes","update_s")})
            bank[a],headers[a] = m,r
        plain = bank["fusion"]
        lost = ~plain & bank["snet"] & ~bank["tnet"]
        for a,m in bank.items():
            ref = headers[a]
            correct = count(m)
            gain = count(m & ~plain)
            damage = count(plain & ~m)
            assert correct==count(plain)+gain-damage
            assert abs(100*count(m&edge)/count(edge)-float(ref["edge10_pct"]))<1.e-7
            rows.append(dict(scene=s, split="train" if s in TRAIN else "dev",arm=a,seed=k,
                **{key:float(ref[key]) for key in SUMMARY}, valid=total, correct=correct,
                fix_pp=100*gain/total,harm_pp=100*damage/total,
                inside_harm_pct=100*count(plain&~m&interior)/count(interior),
                target=count(lost),restored=count(lost&m),recovered_only_here=count(lost&m&~bank["ddd"]),
                recovered_only_direct=count(lost&~m&bank["ddd"]),
                improves_direct=count(m&~bank["ddd"]),worsens_direct=count(bank["ddd"]&~m),
                same_map=int(ref["map_sha"]==headers["ddd"]["map_sha"])))
    return rows,receipt


def paired(rows, treatment, reference):
    def lookup(arm):
        return {(r["scene"],r["seed"]):r["ok10_pct"] for r in rows if r["arm"]==arm}
    A,B = lookup(treatment), lookup(reference)
    assert set(A)==set(B) and len(A)==12
    names = sorted({s for s,_ in A})
    difference = np.array([[A[s,k]-B[s,k] for k in SEEDS] for s in names])
    d = difference.mean(1)
    per_seed = difference.mean(0)
    loo = (d.sum()-d)/3
    boot = np.mean(d[np.array(list(itertools.product(range(4),repeat=4)))],1)
    stable = d.mean()>0 and (d>0).sum()>=3 and (per_seed>0).sum()>=2 and loo.min()>0
    return dict(arm=treatment,ref=reference,delta_pp=d.mean(),pos_scenes=int((d>0).sum()),
                pos_seeds=int((per_seed>0).sum()),min_loo=loo.min(),wins=int((difference>0).sum()),
                ties=int((difference==0).sum()),losses=int((difference<0).sum()),stable=int(stable),
                resample_lo=np.percentile(boot,2.5),resample_hi=np.percentile(boot,97.5),
                **{s:d[i] for i,s in enumerate(names)},**{f"seed{k}":per_seed[i] for i,k in enumerate(SEEDS)})


def report():
    collect(JOBS,"learn")
    rows, costs = [], []
    for s in SCENES:
        points, info = scene(s)
        rows.extend(points)
        costs.extend(info)
    assert len(costs)==126
    grouped = []
    for split in ("dev","train"):
        for arm in (*CONTROLS,*ARMS):
            records = [u for u in rows if u["split"]==split and u["arm"]==arm]
            assert len(records)==(12 if split=="dev" else 9)
            fields = SUMMARY+("fix_pp","harm_pp","inside_harm_pct")
            sums = ("improves_direct","worsens_direct","target","restored","recovered_only_here",
                    "recovered_only_direct","same_map")
            grouped.append(dict(split=split,arm=arm,**{k:mean(z[k] for z in records) for k in fields},
                                **{k:sum(z[k] for z in records) for k in sums}))
    dev = [r for r in rows if r["split"]=="dev"]
    pairs = [paired(dev,a,b) for a in ARMS for b in ("ddd","vpool","snet","tnet","joint","pool") if a!=b]
    decisions = []
    g = {r["arm"]:r for r in grouped if r["split"]=="dev"}
    for a in ARMS:
        checks = {r["ref"]:r["stable"] for r in pairs if r["arm"]==a}
        new = g[a]
        edge = new["edge10_pct"]-g["snet"]["edge10_pct"]
        harm = new["inside_harm_pct"]-g["snet"]["inside_harm_pct"]
        fix = new["fix_pp"]-g["tnet"]["fix_pp"]
        passed = checks["ddd"] and checks.get("vpool",0) and edge>=0 and harm<0 and fix>0
        decisions.append(dict(arm=a,primary=int(a=="vjoint"),stable_direct=checks["ddd"],
            stable_pool=checks.get("vpool",""),edge_vs_s=edge,inside_harm_vs_s=harm,fix_vs_t=fix,
            all_criteria=int(bool(passed))))
    for name, output in (("paired",pairs),("macros",grouped),("regions",rows),
                         ("writers",costs),("verdict",decisions)):
        publish(OUT,name,output)
    print("primary verdict",decisions[0],flush=True)


if __name__=="__main__":
    os.chdir(DATA)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=="report":
        report()
    else:
        tasks = [(s,a,k) for a,k in JOBS for s in SCENES]
        model = metric()
        for s,a,k in tasks[int(sys.argv[1])::int(sys.argv[2])]:
            score(s,a,k,model)
