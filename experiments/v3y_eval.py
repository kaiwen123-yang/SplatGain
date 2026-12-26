"""Paired causal message interventions at identical coverage and native delivered sizes."""
from hashlib import sha256
from statistics import mean
import os
import sys
import time
import numpy as np
import cv2
import torch

from experiments.v3w_data import DOMAIN, digest, directory, load, on_disk, read, publish
from experiments.v3y_learn import MAIN, PUB, restore, KINDS, SEEDS, code
from experiments.v3x_compare import PATH, encode, readout, metric, refine, paired, SUMMARY
from splatgain.v3y_field import materialize, adjusted, annotate, support

DEV = ("1_desk","1_desk2","1_xyz","1_room")
ARMS = (*KINDS,"blind","shift","centres","shape")
JOBS = [(a,k) for k in SEEDS for a in ARMS]


def fingerprint(value):
    return sha256(value.detach().cpu().numpy().tobytes()).hexdigest()


def prior(s,data,info):
    raw,calib = [directory("smooth",s,x) for x in ("solve3","both3")]
    for d in (raw,calib):
        log, = read(d/"sealed.csv")
        assert all(info[k]==log[k] for k in ("track","sensor"))
        assert log["map_sha"]==digest(d/"field.npz")
    g,g1 = on_disk(raw),on_disk(calib)
    fixed = g1[:,7:11]/g[:,7:11]
    ii = torch.arange(len(data.T),device=data.T.device)
    idx,ok = support(data,ii)
    uid = (idx+ii[:,None]*19200)[ok]
    record, = read(PATH/s/"direct/seal.csv")
    assert record["uid"]==fingerprint(uid) and record["fixed"]==fingerprint(fixed)
    assert len(uid)==len(g)==int(record["points"])
    # A separate implementation of the analytic branch has to reproduce the established field.
    analytic,_ = materialize(data,0,len(ii))
    torch.testing.assert_close(analytic,g,atol=2.e-6,rtol=2.e-6)
    return g1,fixed,annotate(data,ii,fixed),record


def run(s):
    if s not in DEV:
        raise ValueError(s)
    os.chdir(DOMAIN["smooth"])
    data,info = load("smooth",s)
    direct,fixed,domain,r = prior(s,data,info)
    for k in SEEDS:
        cache = None
        for a in ARMS:
            d = MAIN/s/f"{a}_{k}"
            source = a if a in KINDS else "attention"
            m, = read(MAIN/f"fit/{source}_{k}/receipt.csv")
            assert m["code"]==code()
            if (d/"seal.csv").exists():
                h, = read(d/"seal.csv")
                assert h["sha"]==digest(d/"field.sg16") and h["weights"]==m["filesha"]
                assert all(h[key]==r[key] for key in ("track","uid","fixed","bytes","sensor"))
                continue
            msg = a if a in ("blind","shift") else "none"
            with torch.no_grad():
                if a in ("centres","shape") and cache is not None:
                    g = cache
                else:
                    net,h = restore(source,k)
                    raw,twist = materialize(data,0,len(data.T),net,domain,msg)
                    g = adjusted(raw,fixed)
                    if source=="attention" and msg=="none":
                        cache = g
                    del net,raw
                if a=="centres":
                    g = torch.cat((g[:,:3],direct[:,3:]),1)
                if a=="shape":
                    g = torch.cat((direct[:,:3],g[:,3:]),1)
                assert len(g)==len(direct) and (g[:,10]>0).all() and (g[:,10]<1).all()
                shift = (g[:,:3]-direct[:,:3]).norm(dim=1)
                assert torch.isfinite(g).all()
            film, trace = refine(g,data,steps=3,mode="uniform",robust_scale=None)
            assert torch.equal(film[:,:11],g[:,:11])
            sha,size = encode(film,d)
            assert size==int(r["bytes"])
            rec = dict(**info,arm=a,seed=k,weights=m["filesha"],sha=sha,bytes=size,points=len(g),
                       uid=r["uid"],fixed=r["fixed"],center_displacement_mm=1000*float(shift.mean()),
                       initial=trace[0]["objective"],final=trace[-1]["objective"])
            publish(d,"seal",[rec])
            print(s,a,k,"sealed",size,rec["center_displacement_mm"],flush=True)
    del data,direct,domain
    model = metric()
    for a,k in JOBS:
        d = MAIN/s/f"{a}_{k}"
        if (d/"result.csv").is_file():
            continue
        q = readout(s,d,model)
        publish(d,"result",[dict(views_sha=digest(d/"views.csv"),**q)])
        print(s,a,k,q["ok10_pct"],q["psnr"],flush=True)


def collect():
    rows,receipt,expanded = [],[],[]
    for s in DEV:
        base, = read(PATH/s/"direct/seal.csv")
        q0, = read(PATH/s/"direct/result.csv")
        assert digest(PATH/s/"direct/field.sg16")==base["sha"]
        for a,k in JOBS+[(p,k) for p in ("direct","v3w") for k in SEEDS]:
            if a in ("direct","v3w"):
                d = PATH/s/("direct" if a=="direct" else f"attention_{k}")
            else:
                d = MAIN/s/f"{a}_{k}"
            h, = read(d/"seal.csv")
            q, = read(d/"result.csv")
            assert digest(d/"field.sg16")==h["sha"] and h["scene"]==s
            assert all(h[x]==base[x] for x in ("track","sensor","uid","fixed","points","bytes"))
            assert all(q[x]==q0[x] for x in ("views","missing","planned","valid"))
            if a in ARMS:
                assert q.pop("views_sha")==digest(d/"views.csv")
                assert float(h["initial"])>=float(h["final"])
                receipt.append(h)
            rows.append(dict(scene=s,arm=a,seed=k,points=h["points"],**q))
            expanded.append(dict(scene=s,arm=a,seed=k,**{x:float(rows[-1][x]) for x in SUMMARY}))
    assert len(rows)==108 and len(receipt)==84
    stats = {}
    for a in ("direct","v3w",*ARMS):
        items = [u for u in expanded if u["arm"]==a]
        stats[a] = {x:mean(q[x] for q in items) for x in SUMMARY}
    pairs = []
    x = stats["attention"]
    for a,y in stats.items():
        if a=="attention":
            continue
        r = paired(expanded,"attention",a)
        breadth = r["delta_pp"]>0 and r["pos_scenes"]>=3 and r["pos_seeds"]==3
        geo = x["edge10_pct"]>=y["edge10_pct"] and x["miss_pct"]<=y["miss_pct"] and x["mae_cm"]<=y["mae_cm"]
        photo = x["ssim"]>=y["ssim"] and x["psnr"]>=y["psnr"] and x["lpips"]<=y["lpips"]
        pairs.append(dict(**r,registered=int(a in ("direct","pool","external","blind","shift")),
                          breadth=int(breadth),geometry=int(geo),color=int(photo),passes=int(geo and breadth)))
    for name,data in (("feedback",rows),("feedback_receipts",receipt),("feedback_pairs",pairs),
                      ("feedback_summary",[dict(arm=k,**v) for k,v in stats.items()])):
        publish(PUB,name,data)
    print("all five",all(x["passes"] for x in pairs if x["registered"]),flush=True)


if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.09)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(sys.argv[1])
