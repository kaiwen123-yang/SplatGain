"""Predeclared object-study internal calibration. The held group cannot be read by this entry point."""
import os
import sys
import json
import time
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from experiments.v7_map import ROOT,sha,atomic,emit,read,setup,run
from experiments.v7_owner import VALID,KINDS,restore,verify
from experiments.v7_windows import block,files,WINDOWS
from experiments.v7_scanbank import STORE,HERE,source,sealed,evidence,data
from experiments.v7_sources import relative
from experiments.v7_seams import solids,counts
from experiments import v5_score as scoring
from splatgain.v5_wire import decode,encode
from splatgain.v7_write import PROFILES,revise
from splatgain.v7_rgb import correct
from splatgain.v7_project import accumulate,apply
from splatgain.v7_replenish import camera

DEST=HERE/"inner"
ACTORS=(*KINDS,"local")
FLAGS=("fixed","mute","permute","nocross","noimage","uniform")
LOCK=("locked","norigid","noold","nonew","noactor","roll")
PREDICT=(*ACTORS,*FLAGS)
GRID=tuple(f"{a}_{profile}"for a in (*ACTORS,"analytic") for profile in PROFILES)
ARMS=("protected","candidate","project","color",*GRID,*(a+"_locked"for a in ACTORS),
      *(a+"_main"for a in FLAGS),*("joint_"+a for a in LOCK[1:]))


def sensor(s):
    c,z,k,T,g=source(s)
    raw=sealed(s,"protected.sgx").read_bytes()
    base=torch.tensor(decode(raw),device="cuda")
    f=torch.load(sealed(s,"field.pt"),map_location="cuda",weights_only=True)
    obs,texture=evidence(s)
    obs=obs.float()
    hints=obs.new_zeros(*obs.shape[:3],8)
    hints[obs[...,9]>.5]=texture.float()
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    return raw,base,f,(obs,hints),rgb,depth,k,T


def decode_record(pack,rows):
    def combine(v):
        return v.transpose(0,1).flatten(1,2).contiguous()
    item={k:combine(pack[v]).cuda()for k,v in (("px","px"),("old","id"),("match","match"))}
    item.update(stats=combine(torch.stack([x[0]for x in rows])),pose=torch.stack([x[1]for x in rows]))
    assert item["stats"].shape==(*item["px"].shape,13)
    assert item["stats"].isfinite().all()and item["pose"].isfinite().all()
    assert torch.all(item["pose"][:,0]==0.)
    return item


def result(out):
    # Every array is sensor-only. No instructor labels, query views or object masks.
    layers=torch.stack([out[k].sigmoid()for k in ("open","support","birth","opacity")],-1)
    return torch.cat([out["prob"],layers,out["utility"],out["uv"]],-1).half(),out["x"].float()


@torch.inference_mode()
def predict(s,net,variant="live"):
    pack,_=files(s,"real",False)
    rows=[]
    for i in range(WINDOWS):
        b,y=block(s,"real",i,False)
        assert y is None
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=net(b,variant)
        rows.append(result(out))
    return decode_record(pack,rows)


class Collector:
    def __init__(self,folder,s,start):
        self.dir=folder
        self.dir.mkdir(exist_ok=True,parents=True)
        self.rows=[]
        self.s=s
        self.start=start

    def put(self,label,cloud,h="none",counts=None,elapsed=0.):
        if torch.is_tensor(cloud):
            code=encode(cloud.cpu().numpy())
        else:
            code=cloud
        decoded=decode(code)
        assert np.isfinite(decoded).all()and (decoded[:,7:10]>0.).all()
        name=self.dir/(label+".sgx")
        name.with_suffix(".part").write_bytes(code)
        name.with_suffix(".part").replace(name)
        p=(0,0,0,0)if counts is None else list(map(int,counts))
        self.rows.append(dict(scene=self.s,arm=label,source=self.start,model=h,field=sha(name),
             points=len(decoded),size=len(code),opening=p[0],possible=p[1],shrunk=p[2],solid=p[3],elapsed=elapsed))
        print(self.s,label,len(decoded),p)

    def finish(self,requested):
        index={r["arm"]:r for r in self.rows}
        assert set(index)==set(requested)and len(index)==len(requested)==len(self.rows)
        atomic(self.dir/"sealed.json",[index[a]for a in requested])


def colors(f,base,k,T,d,rgb):
    g=f.clone()
    g[:,11:]=(g[:,11:]+.8*correct(g,base,k,T,(d,rgb))).clamp(0,1)
    return g


@torch.inference_mode()
def generate(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    raw,base,f,ev,rgb,d,k,T=sensor(s)
    collector=Collector(DEST/"maps"/s,s,sha(sealed(s,"field.pt")))
    collector.put("protected",raw)
    collector.put("candidate",sealed(s,"candidate.sgx").read_bytes())
    K,V=camera(k,T,f)
    stat,n=accumulate(f,K,V,d,*ev)
    collector.put("project",apply(f,stat),counts=n)
    collector.put("color",colors(f,base,k,T,d,rgb))
    def save(tag,b,g,profile="main",variant="live"):
        torch.cuda.synchronize()
        start=time.monotonic()
        field,count=revise(f,ev,b,rgb,d,k,T,profile=profile,variant=variant)
        field=colors(field,base,k,T,d,rgb)
        torch.cuda.synchronize()
        collector.put(tag,field,g,count,time.monotonic()-start)
    for kind in ACTORS:
        net,h=restore(kind,11)
        result=predict(s,net)
        for key in PROFILES:
            save(kind+"_"+key,result,h,key)
        save(kind+"_locked",result,h,variant="locked")
        if kind=="joint":
            for key in PROFILES:
                save("analytic_"+key,result,"none",key,"analytic")
            for flag in LOCK[1:]:
                save("joint_"+flag,result,h,variant=flag)
            for flag in FLAGS:
                save(flag+"_main",predict(s,net,flag),h)
        del net,result
    collector.finish(ARMS)


def probes(s):
    if s not in VALID:
        raise ValueError("only the four internal validation objects may be scored here")
    manifest=json.loads((STORE/s/"manifest.json").read_text())
    data.validate(s,manifest)
    return query_stream(manifest)


def query_stream(manifest):
    from experiments.v3l_score import measured
    from splatgain.v3af_shape import triples
    K=np.asarray(manifest["K"],dtype="d")
    def read_channel(r,k):
        f=STORE/r[k]
        assert sha(f)==manifest["hashes"][r[k]]
        img=cv2.imread(str(f),cv2.IMREAD_UNCHANGED)
        assert img is not None and img.shape[:2]==(480,640)
        return img
    for r in manifest["frames"]:
        if r["role"]!="query":
            continue
        rgb=read_channel(r,"rgb")[:,:,::-1].copy()
        depth=read_channel(r,"reference").astype("d")/256.
        obj=read_channel(r,"mask")
        if obj.ndim==3:
            assert np.array_equal(obj[...,0],obj[...,1])and np.array_equal(obj[...,0],obj[...,2])
            obj=obj[...,0]
        assert np.isin(obj,(0,255)).all()and r["index"]%4==3
        yield (relative(manifest,r),rgb,depth,K,measured(SimpleNamespace(depth=depth)),
               {radius:triples(depth,radius)for radius in (3,7)},obj>0)


def stats(targets,pred,baseline):
    from collections import Counter
    result=Counter()
    for i,item in enumerate(targets):
        regions,body,ring,valid,depth=item
        for radius,values in regions.items():
            ix,ref,high=values
            for key,pick in (("flat",~high),("pattern",high)):
                idx=ix[pick]
                count=counts(pred[i].ravel()[idx],ref[pick],baseline[i].ravel()[idx],key+str(radius)+"_")
                result.update(count)
        for key,region in (("object",body),("ring",ring)):
            ok=valid&region
            z=pred[i]
            distance=z-depth
            flags=dict(n=ok,ok2=(z>0)&(abs(distance)<=.02),ok10=(z>0)&(abs(distance)<=.1),
                       missed=z<=0,near=(z>0)&(distance<-.1),far=(z>0)&(distance>.1))
            result.update({key+"_"+k:int((flag&ok).sum()) for k,flag in flags.items()})
    return dict(result)


def prepare_targets(views):
    targets=[]
    for pose,rgb,z,K,geo,test,mask in views:
        q=SimpleNamespace(depth=z,rgb=rgb)
        ring=(cv2.dilate(mask.astype("u1"),np.ones((7,7),"u1"))>0)&~mask
        targets.append(({r:solids(q,mask,r)for r in (3,7)},mask,ring,geo[0],z))
    return targets


@torch.inference_mode()
def assess(s,views,fields):
    from experiments.v3o_controls import metric
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    assert len(views)==6
    ctx=scoring.geometry(views)
    targets=prepare_targets(views)
    cnn=metric()
    output=[]
    base=None
    reference=None
    for name,cloud in fields:
        values,base,color,z=scoring.score_batch(cloud,ctx,cnn,base)
        data=scoring.result(s,name,values,len(views),ctx[2].numel(),int(ctx[-1].sum()))
        if reference is None:
            assert name=="protected"
            reference=z.cpu().numpy()
        assert data["net"]==data["ok10"]-(output[0]["ok10"] if output else data["ok10"])
        output.append(dict(**data,**stats(targets,z.cpu().numpy(),reference)))
        print(s,name,data["ok10"],data["obj3_hit"],data["obj7_hit"])
    return output


def clouds(folder,records):
    from experiments.v3w_quality import planes
    for r in records:
        path=folder/(r["arm"]+".sgx")
        assert sha(path)==r["field"]
        yield r["arm"],planes(torch.tensor(decode(path.read_bytes()),device="cuda"))


def score(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    folder=DEST/"maps"/s
    rows=json.loads((folder/"sealed.json").read_text())
    assert [r["arm"]for r in rows]==list(ARMS)
    emit.save("inner_"+s,assess(s,list(probes(s)),clouds(folder,rows)))


def queue():
    # Only completed weights at the first seed. Check every checkpoint and optimizer before inference.
    for k in ACTORS:
        verify(k,11)
    tasks={s:(set(),"v7_inner",["generate",s],[str((DEST/"maps"/s/"sealed.json").relative_to(ROOT))])for s in VALID}
    deps=set(tasks)
    for s in VALID:
        tasks["score_"+s]=(deps,"v7_inner",["score",s],[f"results/inner_{s}.csv"])
    run("own_inner",tasks,4)
    emit.save("inner_maps",[q for s in VALID for q in json.loads((DEST/"maps"/s/"sealed.json").read_text())])
    emit.save("inner_scores",[q for s in VALID for q in read(ROOT/"results"/f"inner_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="generate":
        generate(sys.argv[2])
    else:
        score(sys.argv[2])
