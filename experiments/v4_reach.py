"""After sealing: distinguish a shortage of nearby centres from wrong surface readouts."""
from collections import Counter
import sys
from scipy.spatial import cKDTree
from experiments.v4_sources import *
from experiments.v4_controls import save
from experiments.v4_queue import run
from splatgain.v3af_shape import paired,Triples
from splatgain.v3x_compact import unpack

ARMS=("base","joint","insert","bound","plain","mute")


def targets(ctx,mask):
    ids=ctx.pivots[ctx.centers]
    b=mask.ravel()
    use=b[ids]&~b[ids-ctx.steps]&~b[ids+ctx.steps]
    pixels,index=np.unique(ids[use],return_inverse=True)
    return Triples(ctx.shape,ctx.radius,pixels,index,ctx.steps[use],ctx.reference[use])


def proximity(t,g,old,T,K):
    """A proximity diagnostic only: an arbitrary Gaussian centre need not cover a pixel."""
    W=np.linalg.inv(T)
    p=g[:,:3]@W[:3,:3].T+W[:3,3]
    uv=p@K.T
    uv=uv[:,:2]/np.maximum(p[:,2:],.01)
    y,x=np.unravel_index(t.pivots,t.shape)
    tree=cKDTree(uv)
    matches=tree.query_ball_point(np.stack([x,y],axis=1),3.)
    depth=np.zeros(len(x))
    depth[t.centers]=t.reference[:,1]
    counts=Counter()
    for j,hits in enumerate(matches):
        idx=np.array(hits,dtype=int)
        idx=idx[abs(p[idx,2]-depth[j])<=.1]
        dist=np.linalg.norm(uv[idx]-[x[j],y[j]],axis=1)
        for r in (1,3):
            near=idx[dist<=r]
            live=near[g[near,10]>0]
            for key,flag in (("any",len(near)>0),("active",len(live)>0),
                             ("old",(live<old).any()),("candidate",(live>=old).any()),
                             ("only_closed",len(near)>0 and len(live)==0)):
                counts[key+str(r)]+=int(flag)
    return counts


def observe(s):
    import torch
    preload()
    from experiments.v4_read import samples
    from experiments.eth_maps import draw,planes
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    d=ROOT/"run/native1"/s
    maps=json.loads((d/"seal.json").read_text())
    totals=[]
    frames=list(samples(s,"main"))
    for arm in ARMS:
        rec,=[r for r in maps if r["arm"]==arm]
        q,= [r for r in read(ROOT/"results"/("native1_"+s+".csv")) if r["arm"]==arm]
        path=d/arm/"field.sg16"
        assert sha(path)==rec["map_id"]==q["field"]
        g=unpack(path.read_bytes())
        cloud=planes(torch.from_numpy(g).cuda())
        stats={3:Counter(),7:Counter()}
        for _,T,c,gt,K,geo,ctx,obj in frames:
            with torch.inference_mode():
                _,z=draw(cloud,T,K,gt.shape)
            for r in stats:
                t=targets(ctx[1][r],obj)
                if not len(t.pivots):
                    continue
                stats[r].update(paired(t,z,relaxed=True))
                stats[r].update(proximity(t,g,rec["old"],T,K))
        for r,v in stats.items():
            assert (v["centers"],v["three_shape"])==(int(q["obj"+str(r)]),int(q["hit"+str(r)]))
            if v["centers"]:
                totals.append(dict(scene=s,arm=arm,radius=r,**v))
    if not totals:
        totals=[dict(scene=s,arm="absent",radius=0,centers=0)]
    save("reach_"+s,totals)


if __name__=="__main__":
    if sys.argv[1:]:
        observe(sys.argv[1])
    else:
        run("reach",{s:(set(),"v4_reach",[s],["results/reach_"+s+".csv"])for s in SCAN[1:]},2)
        rows=[r for s in SCAN[1:]for r in read(ROOT/"results"/("reach_"+s+".csv")) if r["arm"]!="absent"]
        for a in ARMS:
            for radius in (3,7):
                assert sum(int(q["centers"])for q in rows if q["arm"]==a and int(q["radius"])==radius)==(2330 if radius==3 else 11599)
        save("reach",rows)
