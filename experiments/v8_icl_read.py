"""Measure actual sealed maps on clean RGB-D, first mesh surfaces and the known pose trajectory."""
from collections import Counter
from itertools import islice
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v5_score import geometry,result
from experiments.v8_panel import dot,statistics
from experiments.v8_icl_calibrate import K,kernel,room,poses,frame
from experiments.v8_icl_source import slots
from experiments.v8_icl_data import ALL,key,hidden
from experiments.v8_icl_record import checked,validate,fields,dense,external
from experiments.v8_store import gpu,init,parts,reopen
from splatgain.v3af_shape import triples
from splatgain.v8_mesh import render


def targets(j,stamps):
    from experiments.eth_maps import measured
    poses_all=poses(j)[0]
    sensor=np.array([[K[0],0,K[2]],[0,K[1],K[3]],[0.,0.,1.]])
    fn=kernel()
    world,faces=room()
    world[:,0]*=-1.
    for n in stamps:
        T=poses_all[n-1]
        z=frame(j,n,"clean","depth")
        c=frame(j,n,"clean","rgb")
        d=z.astype("d")/5000.
        ref=render(fn,world,faces,T,K)
        zone=hidden(d,T,K)
        sample=(T,c,d,sensor,measured(z),{r:triples(d,r)for r in (3,7)},None)
        yield sample,ref,zone


def output_maps(args):
    from experiments.v3h_render import scene
    label=key(*args)
    entries=[]
    for family,mod in (("source",fields),("dense",dense)):
        for tag,raw in reopen(mod.DEST/label,mod.ARMS):
            bank=tuple(gpu(a)for a in parts(raw))
            entries.append((family,tag,bank,"mix_rgb"))
            if family=="source" and tag in ("separate","full_joint_11"):
                entries.append((family,"old__"+tag,bank[:1],"standard"))
    _,path=external.receipt(label)
    if path:
        entries.append(("external","go",scene(path),"standard"))
    return entries


def subset(z,truth,valid,initial):
    present=(z>0.)&valid
    error=z-truth
    ok10=present&(error.abs()<=.10)
    baseline=initial&valid
    return dict(valid=valid.sum(),ok10=ok10.sum(),ok2=(present&(error.abs()<=.02)).sum(),
                close=(present&(error<-.10)).sum(),distant=(present&(error>.10)).sum(),
                miss=(valid&~present).sum(),fixed=(ok10&~baseline).sum(),damaged=(baseline&~ok10).sum(),
                abs_cap_m=torch.where(present,error.abs().clamp_max(.30),.30)[valid].sum())


def motion(args):
    ids=slots(args[0])[0][1::2]
    truth=poses(args[0])[0][np.asarray(ids)-1]
    for k,p in fields.trajectory(args).items():
        assert truth.shape==p.shape and np.isfinite(p).all()
        distance=np.linalg.norm(truth[:,:3,3]-p[:,:3,3],axis=1)
        angle=(Rotation.from_matrix(truth[:,:3,:3]).inv()*Rotation.from_matrix(p[:,:3,:3])).magnitude()
        yield dict(scene=key(*args),arm=k,cameras=len(p),
                   position_mm=1000.*float(np.sqrt(np.mean(distance**2))),
                   rotation_mrad=1000.*float(np.sqrt(np.mean(angle**2))),
                   position_median=1000.*float(np.median(distance)),rotation_median=1000.*float(np.median(angle)))


@torch.inference_mode()
def evaluate(label,entries,iterator):
    from experiments.v3o_controls import metric
    cnn=metric()
    totals={(family,arm):Counter()for family,arm,_,_ in entries}
    bands={(family,arm,k):Counter()for family,arm,_,_ in entries for k in ("hidden","kept","mesh")}
    assert len(totals)==len(entries)
    views=channels=0
    while True:
        batch=list(islice(iterator,4))
        if not batch:
            break
        frames,ref,zone=zip(*batch,strict=True)
        ctx=geometry(frames)
        assert not ctx[-1].any()
        mesh=gpu(np.stack(ref),torch.double)
        region=gpu(np.stack(zone),torch.bool)
        valid=(mesh>=.30)&(mesh<=8.)
        primary={}
        geometry_good={}
        for family,arm,cloud,mode in entries:
            z,rgb=dot(cloud,ctx,mode)
            anchor="dense"if family=="external"else family
            if arm=="separate":
                assert anchor not in primary
                primary[anchor]=None
                geometry_good[anchor]=valid&(z>0.)&((z-mesh).abs()<=.1)
            stats,base,_=statistics(ctx,z,rgb,cnn,primary[anchor])
            primary[anchor]=base
            totals[family,arm].update(stats)
            for group,eligible in (("hidden",region&ctx[4]),("kept",~region&ctx[4])):
                bands[family,arm,group].update(subset(z,ctx[3],eligible,base[0]))
            bands[family,arm,"mesh"].update(subset(z,mesh,valid,geometry_good[anchor]))
        views+=len(batch)
        channels+=ctx[2].numel()
    out=[]
    zones=[]
    for (family,arm),items in totals.items():
        q=dict(family=family,**result(label,arm,items,views,channels,0))
        assert all(np.isfinite(x)for x in q.values()if isinstance(x,float))
        out.append(q)
        for group in ("hidden","kept","mesh"):
            stats=bands[family,arm,group]
            row={k:(float(x) if k=="abs_cap_m" else int(x))for k,x in stats.items()}
            assert row["valid"]==sum(row[k]for k in ("ok10","miss","close","distant"))
            zones.append(dict(scene=label,family=family,arm=arm,group=group,**row))
        for k in ("valid","ok10","ok2","close","miss","distant"):
            assert zones[-3][k]+zones[-2][k]==q[k]
        assert zones[-3]["fixed"]+zones[-2]["fixed"]==q["gained"]
        assert zones[-3]["damaged"]+zones[-2]["damaged"]==q["harmed"]
    return out,zones


def read_views(args):
    assert args in ALL
    label=key(*args)
    init()
    cv2.setNumThreads(1)
    registered=[r for r in validate() if r["scene"]==label]
    assert registered==[{k:str(x) for k,x in r.items()}for r in checked(args)]
    slots_used,stamps=slots(args[0])
    assert not set(stamps).intersection(slots_used)
    entries=output_maps(args)
    rows,zones=evaluate(label,entries,targets(args[0],stamps))
    assert all(t["views"]==len(stamps)for t in rows)
    save("icl_score_"+label,rows)
    save("icl_zones_"+label,zones)
    save("icl_motion_"+label,list(motion(args)))


def queue():
    assert (ROOT/"receipts/icl_record.exit").read_text().strip()=="0"
    assert len(validate())==2432
    tags=("icl_score","icl_zones","icl_motion")
    jobs={key(*args):(set(),"v8_icl_read",list(args),[f"results/{name}_{key(*args)}.csv"for name in tags])
          for args in ALL}
    run("icl_read",jobs,5)
    for tag in tags:
        save(tag,[q for a in ALL for q in read(ROOT/f"results/{tag}_{key(*a)}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    read_views(tuple(sys.argv[1:])) if sys.argv[1:] else queue()
