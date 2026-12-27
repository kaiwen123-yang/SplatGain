"""Test CUDA ray grouping against the independently compiled CPU raster and enumerated posterior."""
import json
import sys
import cv2
import numpy as np
import torch
import sg_ray_support

from experiments.v3aw_weights import ROOT,OUT,publish,digest
from experiments.v3aw_equations import audit
from experiments.v3aq_delivery import TRACKS,ingest
from splatgain.v3au_rays import rasterize,packet,exchange
from splatgain.v3w_field import orient


def check(key):
    d=ROOT/"preflight"/key
    record=json.loads((ROOT/"preflight"/(key+".json")).read_text())
    source=TRACKS["raw"]/"external/1_desk2/mav0"
    detail=audit(d,record,source)
    raw,meta=ingest(source)
    assert all(record[k]==v for k,v in meta.items()) and record["messages"]==66
    z,c,T,K=raw
    g=np.fromfile(d/"initial.bin","<f4").reshape(-1,11)
    owner=np.fromfile(d/"owner.bin","<i4")
    a=orient(torch.from_numpy(g[:,3:6].copy()).double()).numpy()
    h=np.c_[g[:,:3],a,g[:,6],g[:,6],.2*g[:,6],g[:,7:]]
    rays=rasterize(sg_ray_support,h,owner,T.astype("f"),K.astype("f"),z.astype("f")/5000.,workers=4)
    r=packet(rays,"cpu",dtype=torch.float64)
    p=torch.from_numpy(np.fromfile(d/"posterior.bin","<f4").reshape(-1,9)).double()
    assert torch.allclose(p.sum(1),torch.ones(len(p),dtype=p.dtype),atol=3.e-7,rtol=0.)
    static,denominator=exchange(r,p,mode="frozen")
    current,_=exchange(r,p)
    dynamic=(current-static)*16.
    a=torch.cat(((8.*static).asinh().flatten(1),dynamic.asinh().flatten(1),denominator[:,None].log1p()),1)
    b=torch.from_numpy(np.fromfile(d/"messages.bin","<f4").reshape(-1,66)[:,29:]).double()
    assert a.shape==b.shape
    price=current[:,0]-current[:,1]
    actual=torch.from_numpy(np.fromfile(d/"price.bin","<f4").reshape(-1,9)).double()
    if record["kind"] in (1,4):
        a[:,18:36]=0.
    if record["policy"]=="mute" or record["kind"]==3:
        a.zero_()
    report=dict(probe=key,frames=record["writes"],cpu_hits=rays["observed"],gpu_hits=record["ray_hits"],
                relative_hits=abs(record["ray_hits"]-rays["observed"])/rays["observed"],
                max_message=float((a-b).abs().max()),mean_message=float((a-b).abs().mean()),
                changed_weight=int(((a[:,-1]-b[:,-1]).abs()>1.e-5).sum()),
                max_price=float((price-actual).abs().max()),mean_price=float((price-actual).abs().mean()),
                price_over_1e4=int(((price-actual).abs()>.0001).any(1).sum()),
                price_over_1e3=int(((price-actual).abs()>.001).any(1).sum()))
    print(report,flush=True)
    return detail,report


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    details,groups=zip(*(check(k) for k in sys.argv[1:]))
    publish(OUT,"extended_equations",details)
    publish(OUT,"extended_rays",groups)
    assert all(q["relative_hits"]<.001 and q["mean_price"]<1.e-5 and q["mean_message"]<.0001 for q in groups)
