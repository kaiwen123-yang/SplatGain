"""Measure visibility, pixel support and attribution before changing the mapper."""
import itertools
import sys
import numpy as np
import cv2
from experiments.v4_sources import *
from experiments.v4_controls import save


def stats(stream,phase):
    totals=np.zeros(8,dtype=np.int64)
    last=None
    for i,c,z,K,T in stream:
        H,W=z.shape
        z=np.where((z>=.3)&(z<=8.),z,0.)
        if phase=="eth":
            from experiments.eth_data import sampled
            y,x=sampled(K,z.shape)[1]
            lo=z[y,x]
            back=cv2.resize(lo,(W,H),interpolation=cv2.INTER_NEAREST_EXACT)
        else:
            lo=z[1::4,1::4]
            back=np.repeat(np.repeat(lo,4,0),4,1)
        a,b,d=z[:,3:-3],z[:,:-6],z[:,6:]
        ok=(a>0)&(b>a+.1)&(d>a+.1)
        r=back[:,3:-3]
        good=ok&(np.abs(a-r)<=.10)&(abs(b-back[:,:-6])<=.10)&(abs(d-back[:,6:])<=.10)
        good &= (back[:,:-6]>r+.1)&(back[:,6:]>r+.1)
        totals[:5]+=[1,np.count_nonzero(z),ok.sum(),good.sum(),(ok&(abs(a-r)<=.1)).sum()]
        if last is not None:
            old,origin=last
            y,x=np.nonzero(z[::6,::6]>0)
            y*=6
            x*=6
            M=np.linalg.solve(origin,T)
            X=((np.stack([x,y,np.ones_like(x)],1)@np.linalg.inv(K).T)*z[y,x,None])@M[:3,:3].T+M[:3,3]
            uv=X@K.T
            u,v=np.rint(uv[:,:2]/np.maximum(uv[:,2:],.01)).astype(int).T
            m=(u>=0)&(u<W)&(v>=0)&(v<H)&(X[:,2]>.3)
            Z=old[v[m],u[m]]
            delta=np.abs(Z-X[m,2])
            totals[5:]+=[(Z>0).sum(),((Z>0)&(delta<.02)).sum(),((Z>0)&(delta>.1)).sum()]
        last=z,T
    assert totals[0]>1 and totals[2]>=totals[4]>=totals[3]
    return dict(zip("frames valid thin triple center overlap consistent2 conflict10".split(),totals))


def probe(s):
    if s.startswith("lap"):
        with legacy():
            from experiments.v3bf_scan import private
            rows=[dict(scene=s,mode="x1",**stats(private(s[-1]),"tum"))]
    else:
        rows=[]
        for mode in (("sensor","known") if s in ETH else ("direct","symmetric") if s in TUM else ("sensor",)):
            p,q,c,z,K,T,orig=writes(s,mode=mode)
            for label,t in (("initial",orig),("submitted",T)):
                it=((i,c[i],z[i],K,t[i]) for i in range(len(t)))
                rows.append(dict(scene=s,mode=mode+"_"+label,**stats(it,"eth" if s in ETH else "tum")))
    save("probe_"+s,rows)


def go(s):
    from experiments import v3l_external as ext
    from experiments.eth_audit import compare
    with eth(s) as (v,api):
        from experiments.v3ag_transfer import retain_stage,CONFIG
        dst=ROOT/"external_test/sensor"
        folder=dst/"external"/s
        folder.mkdir(exist_ok=True,parents=True)
        def stage(*args):
            names,m=retain_stage(*args)
            path=folder/"config"/CONFIG
            params=json.loads(path.read_text())
            params.update(qtree_thresh=.035,kf_iters=20,non_kf_iters=10)
            path.write_text(json.dumps(params,indent=2))
            return names,m
        with patch.object(ext,"stage",stage):
            ext.run(dst,Path(os.environ["GOENV"]),s)
        rec,=read(folder/"verified.csv")
        ref=field(s,"go")[1]
        assert rec["sensor"]==ref["sensor"] and rec["track"]==ref["track"]
        check=compare(folder/"mav0/gt_trajectory.csv",folder/"goRun/gt_trajectory.csv-gs.csv")
        assert check["rows"]==int(rec["writes"])==int(rec["keyframes"])
        assert max(check["max_m"],check["max_rad"])<1.e-6
        save("dense_"+s,[dict(scene=s,points=rec["points"],writes=rec["writes"],
                  field=rec["sha"],config=sha(folder/"config"/CONFIG),sensor=rec["sensor"])])


def queue():
    from experiments.v4_queue import run
    jobs={"a":(set(),"v4_controls",[],["results/synthetic.csv"])}
    for s in (*TUM,*ETH,*SCAN,"lap1","lap2","lap3"):
        jobs["c_"+s]=(set(),"v4_probe",["probe",s],["results/probe_"+s+".csv"])
    for i,s in enumerate(ETH[:-1]):
        jobs["b_"+s]=({"b_"+ETH[i-2]} if i>=2 else set(),"v4_probe",["go",s],["results/dense_"+s+".csv"])
    run("diagnosis",jobs,6)


if __name__=="__main__":
    cv2.setNumThreads(1)
    if len(sys.argv)==1:
        queue()
    else:
        {"probe":probe,"go":go}[sys.argv[1]](sys.argv[2])
