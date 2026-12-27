"""Trace how proposal, features, solver input and BF16 logits affect actual hard decisions."""
import json
import os
import cv2
import numpy as np
import torch

from experiments.v3aw_weights import ROOT,OUT,RUN,restore,publish,read,digest
from experiments.v3aq_delivery import TRACKS,ingest,sensors,construct,example
from experiments.v3ag_maps import score_one,queries
from experiments.v3x_export import metric,query_list
from splatgain.v3ah_choices import Board


@torch.no_grad()
def compare():
    home=ROOT/"preflight"
    d=home/"matched"
    r=json.loads((home/"matched.json").read_text())
    raw,meta=ingest(TRACKS["raw"]/"external/1_desk2/mav0")
    assert all(r[k]==x for k,x in meta.items()) and r["nomination"]=="reference"
    src=construct(sensors(raw))
    pack=example(src.data,source=src)
    n=len(src.data.T)
    def array(name,*shape,kind="<f4"):
        return np.fromfile(d/(name+".bin"),kind).reshape(*shape)
    def gpu(name,*shape):
        return torch.from_numpy(array(name,*shape)).cuda()
    owner=array("owner",-1,kind="<i4")
    actual=src.owner.cpu().numpy()
    assert np.array_equal(owner,actual)
    a=src.field.cpu().numpy()
    b=array("initial",-1,11)
    delta=abs(a[:,:3]-b[:,:3]).max(1)*1000
    rgb=abs(a[:,11:]-b[:,8:]).max(1)
    native_features=gpu("features",n,192,70)
    m=6*(n-1)
    local=gpu("local",-1,8)
    R=gpu("white",-1,m)
    Q=local[:,[4,5,5,6]].reshape(-1,2,2).contiguous()
    native=Board(gpu("chol",m,m).T.tril().contiguous(),gpu("right",m),R,local[:,2:4].contiguous(),
                 local[:,:2].contiguous(),Q,gpu("counts",-1,2).view(torch.int32)>0)
    oracle=Board(**pack["board"])
    assert torch.equal(native.available,oracle.available)
    chosen=gpu("action",-1,2)
    x0=gpu("twist",-1)
    margin=gpu("margin",-1)
    model,receipt=restore("ah","joint",11)
    assert receipt["final"]==r["weights"]
    model=model.cuda()
    stats=[]
    for key,basis,features in (("native_board",native,native_features),
                             ("native_features",oracle,native_features),
                             ("native_equations",native,pack["features"]),
                             ("reference",oracle,pack["features"])):
        with torch.autocast("cuda",torch.bfloat16):
            x,u,details=model(basis,features,hard=True,temperature=.4)
        different=(abs(u-chosen)>1.e-6)&oracle.available
        changed=different.any(1)
        stats.append(dict(source=key,blocks=len(u),active=int(oracle.available.any(1).sum()),
                         changed=int(changed.sum()),old=int(different[:,0].sum()),
                         birth=int(different[:,1].sum()),admitted=int(((u[:,1]>-.25)&oracle.available[:,1]).sum()),
                         birth_flips=int((((u[:,1]>-.25)!=(chosen[:,1]>-.25))&oracle.available[:,1]).sum()),
                         native_activated=r["born"],largest_margin=float(margin[changed].max()) if changed.any() else 0.,
                         large=int((changed&(margin>.03)).sum()),correction_linf=float(abs(x-x0).max())))
    publish(OUT,"hard_choices",stats)
    features=[]
    for name,i,j in (("pixels",0,30),("old",30,45),("proposals",45,60),("equations",60,70),("all",0,70)):
        A,B=native_features[:,:,i:j],pack["features"][:,:,i:j]
        difference=abs(A-B)
        features.append(dict(part=name,channels=j-i,maximum=float(difference.max()),
                             mean=float(difference.mean()),relative=float(difference.norm()/B.norm())))
    publish(OUT,"features",features)
    counts=dict(old=src.count,points=len(a),owner_changed=int((owner!=actual).sum()),
                peak_max=float(abs(a[:,10]-b[:,7]).max()),rgb_max=float(rgb.max()),
                width_max_um=float(abs(a[:,7]-b[:,6]).max()*1.e6),
                median_um=float(np.median(delta)*1.e3),p99_um=float(np.quantile(delta,.99)*1.e3),
                max_um=float(delta.max()*1.e3))
    publish(OUT,"proposal_geometry",[counts])
    print(counts,stats,flush=True)
    return stats


@torch.no_grad()
def reread():
    os.chdir(TRACKS["raw"])
    query_list.cache_clear()
    net=metric()
    src=queries("1_desk2")
    base,rows={},[]
    for name,d in (("python",RUN/"integrated/smokecold"),("scaled",ROOT/"preflight/rawdesk2"),
                   ("reference",ROOT/"preflight/matched")):
        h=digest(d/"field.sg16")
        if name!="python":
            f="entry.json" if name=="scaled" else "matched.json"
            assert json.loads((ROOT/"preflight"/f).read_text())["map_id"]==h
        place=ROOT/"parity"/name
        place.mkdir(exist_ok=True,parents=True)
        file=place/"field.sg16"
        if not file.exists():
            file.symlink_to(d/"field.sg16")
        assert file.samefile(d/"field.sg16")
        rec=score_one("1_desk2",place,net,src,base)
        if name=="python":
            r,=[q for q in read(RUN/"results/v3aq/repeat_scores.csv") if q["arm"]=="cold"]
            assert r["map_id"]==h and r["table"]==rec["table"]
        rows.append(dict(arm=name,map_id=h,**rec))
        print(name,rec["ok10_pct"],rec["gained"],rec["harmed"],flush=True)
    publish(OUT,"preflight_scores",rows)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    compare()
    reread()
