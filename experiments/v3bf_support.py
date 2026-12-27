"""Diagnose real support repeatability by projection from the frozen two room candidates.

Additional poses come from the original ORB registration and the existing
evaluation camera file. No evidence from this check enters map generation.
"""
import os
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3bf_limits import OUT,cluster,publish,read,digest
from experiments.v3bf_scan import TRACKS,source_folder,pairs,RUN
from experiments.v3bf_offsets import sheet
from experiments.v3bf_activate import source as parent,ROOT as EDIT

ROOM="1_room"
VIEW=TRACKS["raw"]
TARGET=RUN/"evidence_room"


def groups(method):
    cloud,entry,obs,where=parent("raw",ROOM,method)
    result=[]
    for g in cluster(obs):
        kind,q,_=sheet(g)
        if kind=="accept":
            result.append((q,{int(x.frame) for x in g}))
    record=read(EDIT/"raw"/ROOM/method/"maps.csv")[0]
    assert len(result)==int(record["sheets"])
    return result


def measurements(which):
    if which=="held":
        from experiments.v3l_score import query_list
        os.chdir(VIEW)
        query_list.cache_clear()
        for i,x in query_list(ROOM):
            assert i%40==39
            if x.pose is not None:
                yield i,x.pose,x.K,x.depth.astype("d"),np.rint(255.*x.rgb).astype("u1")
        return
    original=VIEW/"external"/ROOM
    meta,=read(original/"chain.csv")
    assert digest(original/"registration.csv")==meta["raw_path_sha"]
    root=source_folder(ROOM,4)
    schedule,_=pairs(root)
    for r in read(original/"registration.csv"):
        i=int(r["index"])
        assert i%4==0 and i%40!=39
        if not int(r["located"]):
            continue
        h=json.loads(schedule[i][2])
        raw=cv2.imread(str(root/h["depth"]),-1)
        rgb=cv2.imread(str(root/h["rgb"]),1)
        assert raw.shape==(480,640) and rgb.shape==(480,640,3)
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_quat([float(r["q"+k]) for k in "xyzw"]).as_matrix()
        pose[:3,3]=[float(r["p"+k]) for k in "xyz"]
        yield i,pose,np.array(h["K"]),raw.astype("d")/5000.,rgb[:,:,::-1].copy()


def stats(q,T,K,d,rgb):
    # A sensor can see only a fraction of a candidate. Count every valid
    # measurement inside the projection, with occlusion and gaps separate.
    base=T[:3,3]
    target=(q.center-base)@T[:3,:3]
    if target[2]<.3:
        return None
    u,v=q.basis[:,0]*(q.width/2+.032),q.basis[:,1]*q.span*.45
    points=target+np.stack([-u-v,u-v,u+v,-u+v])@T[:3,:3]
    if points[:,2].min()<=.1:
        return None
    p=points[:,:2]/points[:,2:]*K.diagonal()[:2]+K[:2,2]
    lo=np.maximum(np.floor(p.min(0)).astype(int),0)
    hi=np.minimum(np.ceil(p.max(0)).astype(int)+1,[640,480])
    if (lo>=hi).any():
        return None
    y,x=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    ray=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)),axis=-1)@T[:3,:3].T
    n=q.basis[:,2]
    den=ray@n
    t=((q.center-base)@n)/np.where(abs(den)>.001,den,1.)
    uv=(base-q.center+ray*t[:,:,None])@q.basis
    a=abs(uv[:,:,0])-.5*q.width
    root=(abs(den)>.001)&(abs(uv[:,:,1])<=q.span*.45)&(t>=.3)&(t<=8.)
    center=root&(a<=0.)
    flank=root&(a>=.006)&(a<.030)
    if not center.any():
        return None
    measured=d[y,x]
    valid=(measured>=.30)&(measured<=8.)
    on=(abs(measured-t)<=.1)&valid
    clear=valid&(measured>t+.1)
    front=valid&(measured<t-.1)
    output={}
    for name,area in (("center",center),("side",flank)):
        for field,bits in (("planned",area),("valid",valid),("support",on),("clear",clear),("front",front)):
            output[name+"_"+field]=int((bits&area).sum())
        assert output[name+"_valid"]==sum(output[name+"_"+k] for k in ("support","clear","front"))
    focus=np.rint(target[:2]/target[2]*K.diagonal()[:2]+K[:2,2]).astype(int)
    x0,y0=np.clip(focus-[123,94],[0,0],[640-246,480-188])
    display=rgb.copy()
    boundary=(abs(a)<=.00095)&root
    display[y[boundary],x[boundary]]=[255,72,66]
    seen=np.full_like(rgb,26)
    for mask,color in ((on,[89,201,170]),(clear,[84,156,228]),(front,[235,128,71])):
        mark=mask&(center|flank)
        seen[y[mark],x[mark]]=color
    pair=np.vstack([a[y0:y0+188,x0:x0+246] for a in (display,seen)])
    return output,pair


def process(which):
    TARGET.mkdir(exist_ok=True,parents=True)
    if which=="held":
        assert (TARGET/"sensor.csv").exists()
    cases={(k,j):entry for k in ("compact","au4") for j,entry in enumerate(groups(k))}
    rows=[]
    images={}
    for i,T,K,d,rgb in measurements(which):
        for (arm,j),(q,members) in cases.items():
            family="held" if which=="held" else "fit" if i in members else "intermediate" if i%8==4 else "other"
            computed=stats(q,T,K,d,rgb)
            if computed is None:
                continue
            numbers,example=computed
            rows.append(dict(system=arm,group=j,index=i,kind=family,**numbers))
            key=arm,j,family
            measure=numbers["center_planned"]
            if key not in images or images[key][0]<measure:
                images[key]=measure,i,example
    for (arm,j,family),(_,i,pixels) in images.items():
        dest=TARGET/f"{arm}_{j}_{family}.png"
        assert cv2.imwrite(str(dest),pixels[:,:,::-1])
    publish(TARGET,which,rows)
    print(which,len(rows),flush=True)


def collect():
    rows=read(TARGET/"sensor.csv")+read(TARGET/"held.csv")
    records=[]
    for arm,j in (("compact",0),("compact",1),("au4",0)):
        for kind in ("fit","other","intermediate","held"):
            subset=[r for r in rows if (r["system"],int(r["group"]),r["kind"])==(arm,j,kind)]
            if not subset:
                continue
            values={k:sum(int(r[k]) for r in subset) for k in list(subset[0])[4:]}
            records.append(dict(system=arm,group=j,kind=kind,views=len(subset),
                           example=max(subset,key=lambda q:int(q["center_planned"]))["index"],**values))
    publish(OUT,"support",records)
    publish(OUT,"rays",rows)
    print("verified",len(rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    process("sensor")
    process("held")
    collect()
