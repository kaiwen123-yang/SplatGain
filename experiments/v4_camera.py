"""Post-hoc diagnostics only. Never pass aligned query poses back to fitting."""
import sys
import torch
from experiments.v4_sources import *
from experiments.v4_controls import save


def evaluate(s,mode):
    preload()
    from experiments.eth_maps import draw,planes
    from experiments.v4_read import samples
    from splatgain.v3x_compact import unpack
    from splatgain.v3.tum import poses,pairs
    if s in ETH:
        p,_=field(s,mode=mode)
        with eth(s) as (v,api):
            times=sorted(api.track(v,mode)[0])
            ref=v.truth()
            T=np.fromfile(p.parent/"poses.f32","<f4").reshape(-1,4,4)
            j=next(k for k,i in enumerate(times) if i in ref)
            raw=api.track(v,mode)[0]
            R=(np.eye(4) if mode=="known" else raw[times[j]])@np.linalg.inv(ref[times[j]])
            aligned={i:R@v for i,v in ref.items()}
        frames=list(samples(s,mode))
        cloud=planes(torch.from_numpy(unpack(p.read_bytes())).cuda())
    else:
        from experiments.v3l_score import query_list,field as old
        if s in TUM:
            p,_=field(s,mode=mode)
            loc=BASE/"faster/orb4"
            T=np.fromfile(p.parent/"poses.f32","<f4").reshape(-1,4,4)
            times=[8*i for i in range(len(T))]
            cloud=planes(torch.from_numpy(unpack(p.read_bytes())).cuda())
        else:
            loc=BASE/mode
            records=read(loc/"tracks"/(s+".csv"))
            track={int(q["index"]):np.array(json.loads(q["T_wc"])) for q in records if q["T_wc"]}
            times=sorted(track)
            T=np.stack(list(track.values()))
            cloud=old(loc/"maps"/s/"anchor_0",False)[0]
        folder=loc/"data"/("rgbd_dataset_freiburg"+s)
        seq=pairs(folder)[0]
        refs=poses(folder,[q[0] for q in seq])
        os.chdir(loc)
        query_list.cache_clear()
        probes=[(i,q) for i,q in query_list(s) if q.pose is not None]
        i,q=probes[0]
        R=q.pose@np.linalg.inv(refs[seq[i][0]])
        aligned={i:R@refs[seq[i][0]] for i in times if seq[i][0] in refs}
        frames=[(i,q.pose,q.rgb,q.depth,q.K) for i,q in probes]
    idx=[k for k,i in enumerate(times) if i in aligned]
    P=T[idx].astype("d")
    Q=np.stack([aligned[times[k]] for k in idx])
    X,Y=Q[:,:3,3],P[:,:3,3]
    u,sv,h=np.linalg.svd((Y-Y.mean(0)).T@(X-X.mean(0)))
    u[:,-1]*=np.sign(np.linalg.det(u@h))
    H=np.eye(4)
    H[:3,:3]=u@h
    H[:3,3]=Y.mean(0)-H[:3,:3]@X.mean(0)
    offsets=P@np.linalg.inv(Q)
    rows=[]
    for name in ("original","rigid","nearest_write"):
        val=near=far=ok=miss=0
        for i,t,c,d,K,*rest in frames:
            assert i not in times
            J=offsets[np.argmin(np.abs(np.asarray(times)[idx]-i))]
            U={"rigid":H@t,"nearest_write":J@t,"original":t}[name]
            _,depth=draw(cloud,U,K,d.shape)
            good=(d>=.30)&(d<=8.)
            z=depth[good]
            delta=z.astype("d")-d[good]
            val+=len(z)
            miss+=int((z<=0).sum())
            near+=int(((z>0)&(delta<-.10)).sum())
            far+=int((delta>.10).sum())
            ok+=int(((z>0)&(np.abs(delta)<=.10)).sum())
        assert val==near+far+ok+miss and val>0
        row=dict(scene=s,mode=mode,readout=name,track_samples=len(T),matched=len(X),views=len(frames),
                 median_cm=np.median(np.linalg.norm(X-Y,axis=1))*100,
                 aligned_cm=np.median(np.linalg.norm((H@Q)[:,:3,3]-Y,axis=1))*100,
                 valid=val,ok=ok,close=near,distant=far,miss=miss,ok10_pct=100*ok/val)
        print(row)
        rows.append(row)
    return rows


if __name__=="__main__":
    if not sys.argv[1:]:
        from experiments.v4_queue import run
        run("camera_fixed",{s:(set(),"v4_camera",[s],["results/camera_"+s+".csv"])
                      for s in ("sfm_garden","cables_1","1_room","2_pioneer_slam3")},3)
    else:
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        s=sys.argv[1]
        rows=[]
        with torch.inference_mode():
            for m in (("known","sensor") if s in ETH else ("direct","symmetric") if s in TUM else ("transfer","recovered")):
                rows.extend(evaluate(s,m))
        save("camera_"+s,rows)
