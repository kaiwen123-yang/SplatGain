"""Reallocate the same integer mass on a fixed field, using low-resolution write evidence."""
from hashlib import sha256
from unittest.mock import patch
import json
import sys

import cv2
import numpy as np
import torch

from experiments import v3ac_score as evaluator
from experiments.v3ac_filter import STAGE,PUB,DEV,original,load,publish,read,digest,unpack,TAGS
from splatgain.v3ac_transfer import adjust,exchange
from splatgain.v3z_edges import separated

DEST = STAGE/"exchange"
OUT = PUB/"exchange"
MODES = ("attenuate","narrow","return","general","narrow_return")
ARMS = ("base",)+tuple(f"{k}_{v}" for k in TAGS for v in MODES)


@torch.no_grad()
def support(data,g):
    p = torch.as_tensor(g[:,:3].copy(),device=data.T.device)
    n = len(p)
    vote = torch.full((2,n),2**24,dtype=torch.int32,device=p.device)
    repeated = torch.zeros_like(vote,dtype=torch.bool)
    for i in range(len(data.T)):
        d = data.depth[i].reshape(120,160).cpu().numpy().astype(float)
        slim = separated(d,1)[0]|separated(d,2)[0]
        thin = torch.from_numpy(slim.ravel()).to(p.device)
        T = data.T[i]
        q = (p-T[:3,3])@T[:3,:3]
        z = q[:,2]
        u = q[:,:2]/z[:,None].clamp_min(.1)*data.K.diagonal()[:2]+data.K[:2,2]
        a,b = u.round().long().unbind(1)
        visible = (z>.10)&(a>=0)&(a<160)&(b>=0)&(b<120)
        idx = (b*160+a).clamp(0,19199)
        observed = data.depth[i,idx]
        yes = visible&(observed>0.)&((observed-z).abs()<=(.025+.008*z.square()).clamp_max(.15))
        good = torch.stack((yes,yes&thin[idx]))
        repeated |= good&((i-vote)>=3)
        vote = torch.where(good&(vote>i),i,vote)
    stable,thin = repeated.cpu().numpy()
    assert not np.any(thin&~stable)
    return stable,thin


def build(s):
    parent,header = original(s)
    packet = parent.read_bytes()
    array = unpack(packet)
    a = np.rint(255.*array[:,10]).astype("i8")
    data,meta = load("smooth",s)
    assert all(meta[k]==header[k] for k in ("track","sensor","writes"))
    fixed = STAGE/"tum"/s
    old = read(fixed/"receipt.csv")
    masks = {}
    for key in TAGS:
        r, = [x for x in old if x["arm"]==key]
        source = fixed/key/"field.sg16"
        assert digest(source)==r["map_id"] and header["map_id"]==r["parent"]
        after = unpack(source.read_bytes())
        mask = (array[:,10]>0.)&(after[:,10]==0.)
        assert int(mask.sum())==int(r["selected"])
        masks[key] = mask
    stable,thin = support(data,array)
    dest = DEST/"tum"/s
    records = []
    variants = {"base":(packet,0,0,0,0)}
    for family in TAGS:
        spend,precise,general = exchange(a,masks[family],masks["nominal"],thin,stable)
        assert spend.sum()==precise.sum()==general.sum()
        for variant in MODES:
            give = general if variant=="general" else precise if "return" in variant else 0*spend
            shrink = variant.startswith("narrow")
            product = adjust(packet,spend,give,shrink=shrink)
            variants[family+"_"+variant] = (product,int(spend.sum()),int(give.sum()),
                                              int((spend>0).sum()),int((give>0).sum()))
    for key,(blob,spent,gained,take,receive) in variants.items():
        d = dest/key
        d.mkdir(parents=True,exist_ok=True)
        output = parent if key=="base" else d/"field.sg16"
        if not output.exists():
            tmp = output.with_suffix(".tmp")
            tmp.write_bytes(blob)
            tmp.replace(output)
        assert digest(output)==sha256(blob).hexdigest()
        new = np.rint(255.*unpack(blob)[:,10]).astype("i8")
        if key.endswith(("_return","_general")) and "narrow" not in key:
            assert int(new.sum())==int(a.sum())
        r = dict(**meta,arm=key,points=len(array),bytes=len(blob),parent=header["map_id"],map_id=digest(output),
               stable=int(stable.sum()),thin=int(thin.sum()),selected=take,received=receive,
               source_capacity_used=spent,received_units=gained,alpha_change=int(new.sum()-a.sum()))
        records.append(r)
        print(s,key,take,receive,spent,gained,r["alpha_change"],flush=True)
    assert list(variants)==list(ARMS)
    publish(dest,"receipt",records)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with patch.multiple(evaluator,ARMS=ARMS,PUB=OUT,STAGE=DEST):
        if sys.argv[1]=="collect":
            evaluator.collect()
        else:
            s = sys.argv[1]
            assert s in DEV
            torch.cuda.set_per_process_memory_fraction(.065)
            build(s)
            evaluator.score(s)
