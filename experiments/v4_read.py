"""Sealed view evaluation. Never imported by the reconstruction workers."""
from collections import Counter
import sys

from experiments.v4_sources import *
from experiments.v4_controls import save
from splatgain.v3x_compact import unpack


def samples(s,mode="sensor"):
    from experiments.v3af_reference import context
    if s in ETH:
        from experiments.eth_maps import measured
        with eth(s) as (video,api):
            for i,item in api.queries(video,mode):
                if item is None:
                    continue
                T,c,z=item
                d=z.astype("d")/5000.
                yield i,T,c,d,video.K,measured(z),context(d),None
    elif s in TUM:
        from experiments.v3ag_maps import queries
        from experiments.v3l_score import query_list
        cur=Path.cwd()
        try:
            os.chdir(BASE/"faster/orb4")
            query_list.cache_clear()
            for i,q,geo,ctx in queries(s):
                yield i,q.pose,np.rint(q.rgb*255.).astype("u1"),q.depth.astype("d"),q.K,geo,ctx,None
        finally:
            os.chdir(cur)
            query_list.cache_clear()
    else:
        with legacy():
            from experiments.v3bx_score import prepare
            for i,q,geo,ctx,sensor,obj,zones in prepare(s,"main"):
                yield i,q.pose,q.rgb,q.depth,q.K,geo,ctx,obj


def evaluate(s,items,dest,mode="sensor"):
    preload()
    import torch
    from experiments.eth_maps import metric,draw,load_go,planes,compare,ssim,summary,fill
    from experiments.v3af_reference import counts,report
    from experiments.v3bx_metrics import masked_shape
    from experiments.v3h_stream_report import publish
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.17)
    dest.mkdir(exist_ok=True,parents=True)
    frames=list(samples(s,mode))
    assert frames and len({v[0] for v in frames})==len(frames)
    h=hashlib.sha256()
    for i,T,c,z,K,*_ in frames:
        for v in (np.int64(i),T,c,z,K):
            h.update(v.tobytes())
    net=metric()
    results=[]
    with torch.inference_mode():
        for arm,f,check in items:
            packet=sha(f)
            if check:
                assert packet==check
            cloud=load_go(f) if f.suffix==".ply" else planes(torch.from_numpy(unpack(f.read_bytes())).cuda())
            rows,batch,acc=[],[],Counter()
            for i,T,c,d,K,geo,ctx,mask in frames:
                rgb,z=draw(cloud,T,K,d.shape)
                v=compare(geo,z,z)[0]["sg"]
                tri=counts(d,z,ctx,relaxed=False)
                assert v["ok10"]==tri["ok10"]
                acc.update(tri)
                if mask is not None:
                    for r in (3,7):
                        n,t=masked_shape(ctx[1][r],z,mask)
                        acc[f"obj{r}"]+=n
                        acc[f"hit{r}"]+=t
                rows.append(dict(index=i,**v,sse=int(np.square(c.astype("i4")-rgb).sum(dtype="i8")),
                          channels=c.size,ssim=ssim(c.astype("f")/255.,rgb.astype("f")/255.)))
                batch.append((c,rgb))
                if len(batch)==4:
                    fill(net,batch,rows)
            if batch:
                fill(net,batch,rows)
            publish(dest,arm,rows)
            result=summary(rows)
            assert sum(v["valid"] for v in rows)==result["valid"]
            assert all(v["ok10"]+v["miss"]+v["close"]+v["distant"]==v["valid"] for v in rows)
            out=dict(scene=s,mode=mode,arm=arm,field=packet,table=sha(dest/(arm+".csv")),
                     queries=h.hexdigest(),points=len(cloud[0]),size=f.stat().st_size,**result,
                     **{k:v for k,v in report(acc).items() if k.startswith("r")},
                     **{k:acc[k] for k in ("obj3","hit3","obj7","hit7","r3_three_shape","r7_three_shape")})
            print(s,arm,out["ok10_pct"],out["ok2_pct"],out["lpips"],out["r3_three_shape"],flush=True)
            results.append(out)
    assert len({r["valid"] for r in results})==1
    return results


def dense(s):
    assert s in ETH[:-1]
    f,=(ROOT/"external_test/sensor/external"/s/"goRun/gs/merged").glob("*/point_cloud.ply")
    info,=read(ROOT/"results"/("dense_"+s+".csv"))
    rows=evaluate(s,[("dense",f,info["field"])],ROOT/"read_dense"/s)
    ref=field(s,"go")[1]
    assert int(ref["valid"])==rows[0]["valid"] and int(ref["views"])==rows[0]["views"]
    save("read_"+s,rows)


if __name__=="__main__":
    if len(sys.argv)>1:
        dense(sys.argv[1])
    else:
        from experiments.v4_queue import run
        run("strong_fixed",{s:(set(),"v4_read",[s],["results/read_"+s+".csv"]) for s in ETH[:-1]},3)
