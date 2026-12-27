"""Map at the accepted and common clocks of the original and two past-only recovery front ends."""
from collections import Counter
from hashlib import sha256
from statistics import mean
import sys
from unittest.mock import patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments import v3ag_transfer as first
from experiments.v3av_track import (ROOT,OUT,LANES,LOCK,cohort,video_for,read,publish,digest,recover,panel as track_panel)

SCOPES=("available","common")
MAPS=("native4once","shared_color")
WORK=ROOT/"build"
NAMES=tuple(q+"_"+t for t in SCOPES for q in LANES)


def image_bank(v,ids):
    p=WORK/v.name/"measurements"
    depth,rgb,_=v.mapping(ids)
    for channel,images in (("rgb0",rgb[:,:,:,::-1]),("depth0",depth)):
        d=p/channel/"data"
        d.mkdir(exist_ok=True,parents=True)
        for i,x in zip(ids,images,strict=True):
            filename=f"{i:06d}.png"
            f=d/filename
            if not f.exists():
                old=[first.primary(v.name,m)/"mav0"/channel/"data"/filename for m in ("sensor","known")]
                existing=next((g for g in old if g.is_file()),None)
                if existing is None:
                    assert cv2.imwrite(str(f),x)
                else:
                    f.symlink_to(existing)
            assert np.array_equal(cv2.imread(str(f),-1),x)
    return p


def lane(s,name):
    if name=="dense_available":
        return first.LOCAL
    return WORK/s/name


def folder(s,name):
    return lane(s,name)/"sensor/external"/s/"mav0"


def stage(s):
    with cohort():
        v=video_for(s)
        try:
            data={method:recover(s,method) for method in LANES}
            all_ids=sorted(set().union(*(x[0] for x in data.values())))
            assert all_ids[0]==0 and not set(all_ids)&set(v.queries)
            bank=image_bank(v,all_ids)
            seen,rows={},[]
            for scope in SCOPES:
                for method,(poses,common) in data.items():
                    ids=list(poses) if scope=="available" else common
                    name=method+"_"+scope
                    _,_,sensor=v.mapping(ids)
                    encoded=sha256(np.stack([poses[i] for i in ids]).astype("<f8").tobytes()).hexdigest()
                    source=seen.setdefault((sensor,encoded),name)
                    home=folder(s,source)
                    if source==name and name!="dense_available":
                        images,submitted=[],[]
                        for k in ("rgb0","depth0"):
                            area=home/k
                            area.mkdir(exist_ok=True,parents=True)
                            if not (area/"data").exists():
                                (area/"data").symlink_to(bank/k/"data",target_is_directory=True)
                            assert (area/"data").samefile(bank/k/"data")
                        for j in ids:
                            h=round(float(v.times[j])*1.e9)
                            images.append({"#timestamp [ns]":h,"filename":f"{j:06d}.png"})
                            r=Rotation.from_matrix(poses[j][:3,:3]).as_quat()
                            submitted.append(dict(zip("timestamp px py pz qx qy qz qw".split(),
                                                     [h,*poses[j][:3,3],*r],strict=True)))
                        for k in ("rgb0","depth0"):
                            publish(home/k,"data",images)
                        publish(home,"gt_trajectory",submitted)
                    imgs=read(home/"depth0/data.csv")
                    track=read(home/"gt_trajectory.csv")
                    assert imgs==read(home/"rgb0/data.csv") and len(track)==len(imgs)
                    assert [int(r["filename"][:6]) for r in imgs]==ids
                    for r,x,j in zip(track,imgs,ids,strict=True):
                        assert r["timestamp"]==x["#timestamp [ns]"] and int(r["timestamp"])==round(float(v.times[j])*1.e9)
                        T=np.eye(4)
                        T[:3,:3]=Rotation.from_quat([float(r["q"+k]) for k in "xyzw"]).as_matrix()
                        T[:3,3]=[float(r["p"+k]) for k in "xyz"]
                        assert np.allclose(poses[j],T,atol=1.e-7,rtol=0.)
                    rows.append(dict(scene=s,scope=scope,lane=method,name=name,source=source,writes=len(ids),
                                   sensor=sensor,camera=digest(home/"gt_trajectory.csv"),transform=encoded))
            assert len({q["sensor"] for q in rows if q["scope"]=="common"})==1
            publish(WORK/s,"clocks",rows)
            print("clocks",s,len(seen),len(rows),flush=True)
        finally:
            v.close()


def path(s,instance,mapper):
    return lane(s,instance)/"sensor/maps"/s/mapper/"field.sg16"


def build(s):
    rows=[]
    with cohort():
        v=video_for(s)
        try:
            timings=read(WORK/s/"clocks.csv")
            assert tuple(r["name"] for r in timings)==NAMES
            seen={}
            for r in timings:
                key=r["source"]
                for mapper in MAPS:
                    if (key,mapper) not in seen:
                        if key=="dense_available":
                            h,=[x for x in read(first.PUB/"models.csv") if
                                x["scene"]==s and x["mode"]=="sensor" and x["arm"]==mapper]
                            assert h["sensor"]==r["sensor"] and h["writes"]==r["writes"]
                            rec={k:h[k] for k in ("model","points","bytes","origin")}
                        else:
                            base=lane(s,key)
                            meta=dict(written=r["writes"],sensor=r["sensor"])
                            with patch.object(first,"LOCAL",base):
                                h=first.native(v,"sensor",meta,s,mapper)
                                rec={k:h[k] for k in ("model","points","bytes","origin")}
                        seen[key,mapper]=rec
                    table=seen[key,mapper]
                    assert table["model"]==digest(path(s,key,mapper))
                    rows.append(dict(**r,mapper=mapper,**table))
            publish(WORK/s,"sealed",rows)
            print("sealed",s,len(seen),len(rows),flush=True)
        finally:
            v.close()


def panel():
    track_panel()
    items=[]
    for s in LOCK:
        group=read(WORK/s/"sealed.csv")
        assert [(r["name"],r["mapper"]) for r in group]==[(n,m) for n in NAMES for m in MAPS]
        for q in group:
            assert q["model"]==digest(path(s,q["source"],q["mapper"]))
            assert q["camera"]==digest(folder(s,q["source"])/"gt_trajectory.csv")
        for m in MAPS:
            shared=[x for x in group if x["scope"]=="common" and x["mapper"]==m]
            assert len({(x["sensor"],x["points"],x["bytes"]) for x in shared})==1
        items.extend(group)
    publish(OUT,"maps",items)
    print("sealed all",len(items),sum(q["name"]==q["source"] for q in items),"unique input clocks by mapper")


def score(s):
    import torch
    from experiments.eth_maps import draw,planes,unpack,metric,measured,compare,ssim,fill,summary
    from experiments.v3af_reference import context,counts,report
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    with cohort(),torch.inference_mode():
        v=video_for(s)
        try:
            refs=v.truth()
            probes=read(OUT/"maps.csv")
            instances=[q for q in probes if q["scene"]==s and q["name"]==q["source"]]
            queries=[i for i in v.queries if i in refs]
            data={}
            net=metric()
            anchors=set()
            for q in instances:
                T,common=recover(s,q["lane"])
                first_id=next(j for j in common if j in refs)
                anchors.add(first_id)
                origin=T[first_id]@np.linalg.inv(refs[first_id])
                model=path(s,q["source"],q["mapper"])
                assert q["model"]==digest(model)
                field=planes(torch.from_numpy(unpack(model.read_bytes())).cuda())
                data[q["source"],q["mapper"]]=(field,origin,[],[],Counter())
            assert len(anchors)==1
            for i in queries:
                rgb,z=v.read(i,held=True)
                d=z.astype("d")/5000.
                hit,ctx=measured(z),context(d)
                for field,A,rows,batch,tally in data.values():
                    image,pred=draw(field,A@refs[i],v.K,z.shape)
                    rec=compare(hit,pred,pred)[0]["sg"]
                    shape=counts(d,pred,ctx,relaxed=False)
                    assert rec["ok10"]==shape["ok10"]
                    tally.update(shape)
                    rows.append(dict(index=i,**rec,sse=int(np.square(rgb.astype("i4")-image).sum(dtype="i8")),
                                    channels=rgb.size,ssim=ssim(rgb.astype("f")/255.,image.astype("f")/255.)))
                    batch.append((rgb,image))
                    if len(batch)==4:
                        fill(net,batch,rows)
            results={}
            for (key,m),(_,_,rows,batch,tally) in data.items():
                if batch:
                    fill(net,batch,rows)
                destination=WORK/s/"reads"/key/m
                destination.mkdir(exist_ok=True,parents=True)
                publish(destination,"views",rows)
                shape={k:v for k,v in report(tally).items() if k.startswith("r")}
                results[key,m]=dict(anchor=next(iter(anchors)),planned=len(v.queries),
                               missing_ref=len(v.queries)-len(queries),table=digest(destination/"views.csv"),
                               **summary(rows),**shape)
            publish(WORK/s,"scores",[dict(**q,**results[q["source"],q["mapper"]]) for q in probes if q["scene"]==s])
            print("scored",s,len(data),len(queries),flush=True)
        finally:
            v.close()


def collect():
    panel()
    scores=[]
    for s in LOCK:
        group=read(WORK/s/"scores.csv")
        assert len(group)==12 and len({(q["views"],q["valid"],q["anchor"]) for q in group})==1
        for q in group:
            assert digest(WORK/s/"reads"/q["source"]/q["mapper"]/"views.csv")==q["table"]
        scores.extend(group)
    keys=("ok10_pct","ok2_pct","edge10_pct","close_pct","mae_cm","miss_pct","r3_ok10_pct","r3_side_false_pct",
          "r7_three_shape_pct","ssim","psnr","lpips")
    group=[]
    for name in NAMES:
        for m in MAPS:
            subset=[r for r in scores if r["name"]==name and r["mapper"]==m]
            assert len(subset)==6 and sum(int(r["views"]) for r in subset)==401
            out=dict(name=name,mapper=m,writes=sum(int(r["writes"]) for r in subset))
            for key in keys:
                values=[float(q[key]) for q in subset if q[key]]
                out[key]=mean(values) if values else ""
                out[key+"_n"]=len(values)
            group.append(out)
    publish(OUT,"scores",scores)
    publish(OUT,"summary",group)
    print("verified",sum(int(r["views"]) for r in scores),"logical reads",
          sum(int(r["views"]) for r in scores if r["source"]==r["name"]),"unique reads",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task=sys.argv[1]
    if task in ("panel","collect"):
        {"panel":panel,"collect":collect}[task]()
    else:
        s=sys.argv[2]
        assert s in LOCK
        {"stage":stage,"build":build,"score":score}[task](s)
