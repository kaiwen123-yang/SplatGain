"""One non-spatial ID per fixed section. Audit the full delivered field at that exact section across decisions."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_trace import field,test,valid,frames,ROOT,TOTAL,SCENES
from experiments.v7_map import setup,read,run,sha,emit
from experiments.v7_aperture_packet import sensors,packet
from experiments.v7_aperture_fit import restore
from experiments.v7_halo_trace import local
from experiments.v7_lineage_grid import SETS,items
from experiments.v5_summary import verify_group
from splatgain.v7_virtual import intermediate
from splatgain.v7_aperture_action import probability,predict,choose
from splatgain.v5_wire import decode


def original(s):
    for name,tag,key in items():
        folder=ROOT/tag/"direct/maps"/s
        rec,=[r for r in json.loads((folder/"sealed.json").read_text())if r["arm"]==key]
        path=folder/(key+".sgx")
        assert sha(path)==rec["field"]
        yield name,decode(path.read_bytes())


def encode(depth,truth):
    pred=depth.astype("d")
    seen=valid(pred)
    state=np.where(~seen,0,np.where(abs(pred-truth)<=.10,2,np.where(pred<truth,1,3)))
    gap=(np.minimum(pred[:,0],pred[:,2])-pred[:,1]>.1000001)&seen.all(-1)
    fine=(seen&(abs(pred-truth)<=.02)).all(-1)
    value=(state@np.array([1,4,16])+64*gap+128*fine).astype("u1")
    assert np.array_equal((value&127)==106,test(pred,truth)[1])
    return value


def loss_stage(s,band,k,T,info):
    camera,r,ix,ref=band
    idx,frames,coords,z=local(camera,r,ix,ref,k,T)
    result=np.zeros(len(ix),"u1")
    if not len(idx):
        return result
    samples=info[frames[:,None],coords]
    centers=samples[:,1]
    sides=samples[:,[0,2]]
    a,b=samples[...,1],samples[...,2]
    any_layer=(abs(a-z)<=.1)|((b>a+.1)&(a>=.3)&(abs(b-z)<=.1))
    visible=sides[...,1]>centers[:,1:2]+.10
    target=np.where(visible,sides[...,1],sides[...,2])
    resolved=(abs(centers[:,1]-z[:,1])<=.1)&(target>centers[:,1:2]+.10).all(-1)
    resolved&=(abs(target-z[:,[0,2]])<=.10).all(-1)
    delta=coords[:,[0,2]]-coords[:,1:2]
    w=camera.depth.shape[1]
    aligned=(delta[:,0]==-delta[:,1])&np.isin(abs(delta[:,0]),[r,r*w,r*w-r,r*w+r])
    steps=[centers[:,0]>.5,(samples[...,0]>.5).all(-1),any_layer.all(-1),resolved,centers[:,3]>.32,
           (np.where(visible,sides[...,3],sides[...,4])>.085).all(-1),aligned,centers[:,5]>.5]
    reached=1+np.cumprod(np.stack(steps).astype(int),axis=0).sum(0)
    np.maximum.at(result,idx,reached)
    return result


def checkpoint(s):
    d,rgb,k,T,*_=sensors(s)
    h,w=d.shape[-2:]
    Q=intermediate(T)
    b=packet(s,"middle")
    net,_=restore("joint",11)
    output=predict(net,b)
    p,fg,bg=probability(b,output)
    features=np.zeros((len(Q),h*w,6),dtype="f")
    gathered=torch.stack([torch.ones_like(fg),p[...,2],p[...,5],fg,bg],-1)
    features[np.arange(len(Q))[:,None],b["px"].flatten(1).long().cpu().numpy(),:5]=gathered.flatten(1,2).cpu().numpy()
    f,ids,_,_=choose(b,output,h,w,"both")
    selected={}
    for r in TOTAL:
        keep=torch.isin((ids[:,1]-ids[:,0]).abs(),ids.new_tensor([r,r*w,r*w-r,r*w+r]))
        selected[r]=f[keep].cpu().numpy(),ids[keep,1].cpu().numpy()
    return features,k,Q,selected


@torch.inference_mode()
def examine(s):
    from experiments.eth_maps import planes,draw
    setup()
    torch.cuda.set_per_process_memory_fraction(.066)
    features,k,Q,selected=checkpoint(s)
    versions=[("v6",field(s,"twice")),*original(s)]
    models=[(key,planes(torch.from_numpy(g).cuda()))for key,g in versions]
    output={r:[]for r in TOTAL}
    for j,q,*_ in frames(s):
        tests={}
        for r in TOTAL:
            suffix=f"{j}_{r}.npz"
            path=ROOT/"trace"/s/suffix
            if not path.exists():
                continue
            with np.load(path)as raw,np.load(ROOT/"clearance"/s/suffix)as clear,np.load(ROOT/"rays"/s/suffix)as op:
                ix,ref=raw["ix"],raw["ref"]
                assert np.array_equal(clear["ix"],ix)and raw["all3"].all()
                states=("ridge","center","one","two","unique")
                flags=np.stack([raw["joint_"+key]>0 for key in states],1)
                assert (np.diff(flags.astype(int),axis=1)<=0).all()
                groups=np.stack([clear["all_"+key]for key in ("insufficient","no_pass","one","both_free")],1)
                assert (groups.sum(1)==1).all()
                features[...,5]=0.
                f,where=selected[r]
                features[f,where,5]=1.
                stage=loss_stage(s,(q,r,ix,ref),k,Q,features)
                candidate=encode(op["candidate"],ref)
                data=[dict(scene=s,view=j,radius=r,ordinal=i+1,coincident=int(raw["multi"][i]),
                        same_scale=int(raw["same_scale"][i]),v6_stage=int(flags[i].sum()),
                        evidence=int(groups[i].argmax()),sensor=int(raw["sensor_shape"][i]),
                        no_sensor=int(raw["no_sensor"][i]),k_stage=int(stage[i]),available=int(candidate[i]))
                       for i in range(len(ix))]
                support=op["back"]>=.5
                covered=op["front"]>=.5
                tests[r]=ix,ref,data,support,covered
        if not tests:
            continue
        for name,cloud in models:
            _,z=draw(cloud,q.pose,q.K,q.depth.shape)
            for r,(ix,truth,rows,support,covered)in tests.items():
                actual=z.ravel()[ix].astype("d")
                status=encode(actual,truth)
                if name=="v6":
                    wrong=(abs(actual-truth)>.1)|~valid(actual)
                    reason=np.where(~wrong,0,np.where(~support,1,np.where(covered,2,3)))
                    for t,cause in zip(rows,reason,strict=True):
                        t["blocking"]=int(cause@np.array([1,4,16]))
                for t,v in zip(rows,status,strict=True):
                    t[name]=int(v)
        for r,t in tests.items():
            output[r].extend(t[2])
    for r,lst in output.items():
        emit.save(f"lineage_{r}_{s}",lst)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        assert sys.argv[1]in SCENES
        examine(sys.argv[1])
    else:
        verify_group(ROOT,"k_trace",4)
        assert all((ROOT/"receipts"/f"assay_{key}.json").is_file()for key in SETS)
        tasks={s:(set(),"v7_lineage",[s],[f"results/lineage_{r}_{s}.csv"for r in TOTAL])for s in SCENES}
        run("lineage",tasks,2)
        for r,n in TOTAL.items():
            combined=[q for s in SCENES for q in read(ROOT/f"results/lineage_{r}_{s}.csv")]
            assert len(combined)==n
            emit.save(f"lineage_{r}",combined)
