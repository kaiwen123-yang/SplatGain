"""Select whether to add a seam by inner validation on retained links only."""
from copy import deepcopy
import sys,cv2
import numpy as np
from experiments.v3r_blocked import ROOT,LINK,OUT,PUB,errors,links,Lap,build,folds,bridge_consensus,read,publish,LAPS


def run(n):
    cv2.setNumThreads(1)
    folder=ROOT/f'center/splits/{n}'
    odom=ROOT/'odom'
    a,b=[Lap(odom,folder/'frames',np.load(folder/'K.npy'),i) for i in LAPS if i!=n]
    bank=[r for r in links(LINK,a.n,b.n) if r[0] in a.valid and r[1] in b.valid]
    rows=[]
    decisions=[]
    def predict(fit,excluded):
        banned=np.asarray([r[:2] for r in excluded])
        def outside(i,j):return bool((np.abs(banned-[i,j])>24).all())
        assert all(outside(i,j) for i,j,_,_ in fit)
        def conn(root,x,y):
            with np.load(root/f'bridge{x.n}{y.n}.npz') as f:
                src=[(i,j,T,v) for (i,j),T,v in zip(f['ij'],f['T'],f['votes'],strict=True)
                      if i in x.valid and j in y.valid and outside(i,j)]
            return bridge_consensus({**x.lookup,**y.lookup},x.ids[-1],y.ids[0],src)
        def pose(add):
            return build(deepcopy(a),deepcopy(b),odom,LINK,add,observations=fit,connector=conn)[0]
        raw=pose(False)
        try:seam=pose(True)
        except ValueError as err:
            if str(err)!='unverified boundary':raise
            seam=None
        return raw,seam
    for split,train,test in folds(bank):
        validation=[]
        labels=np.array([i//256 for i,_,_,_ in train])
        for label in np.unique(labels):
            inner=[t for j,t in zip(labels,train) if j==label]
            withheld=np.array([r[:2] for r in inner])
            fit=[t for t in train if (np.abs(withheld-t[:2])>24).all()]
            if len(fit)<5:continue
            plain,plus=predict(fit,inner+test)
            if plus is None:continue
            # Equal temporal blocks. One degree at two metres is about 35 mm.
            def cost(T):
                d,theta=errors(T,inner)
                return np.median(np.hypot(d,2*np.deg2rad(theta)))
            validation.append(cost(plain)-cost(plus))
        wins=int((np.asarray(validation)>0).sum())
        delta=float(np.median(validation)) if validation else 0.
        raw,seam=predict(train,test)
        use=len(validation)>=3 and wins>len(validation)/2 and delta>0 and seam is not None
        chosen=seam if use else raw
        decisions.append(dict(held=n,block=split,train=len(train),inner=len(validation),wins=wins,delta_m=delta,connect=int(use)))
        d,h=errors(chosen,test)
        for order,(v,t) in enumerate(zip(d,h,strict=True)):
            rows.append(dict(held=n,block=split,local_index=order,connect=int(use),meters=v,degrees=t))
        print(decisions[-1],flush=True)
    assert len(rows)==len(bank)
    publish(OUT,f'gate_{n}',rows)
    publish(OUT,f'select_{n}',decisions)


def collect():
    selected=sum([read(OUT/f'select_{n}.csv') for n in LAPS],[])
    raw=sum([read(OUT/f'gate_{n}.csv') for n in LAPS],[])
    old={(r['held'],r['block'],r['local_index'],r['method']):float(r['meters']) for r in read(PUB/'loop_blocks.csv')}
    for r in raw:
        key=r['held'],r['block'],r['local_index'],'seam' if int(r['connect']) else 'graph'
        assert abs(old[key]-float(r['meters']))<1.e-7
    rows=[]
    for n in ('1','2','3'):
        x=[r for r in raw if r['held']==n]
        d,deg=[np.array([float(r[t]) for r in x]) for t in ('meters','degrees')]
        out=dict(held=n,blocks=5,accepted=sum(int(r['connect']) for r in selected if r['held']==n),
                 checks=len(x),median_m=np.median(d),p90_m=np.percentile(d,90),within20=100*(d<.2).mean(),
                 median_deg=np.median(deg))
        print(out)
        rows.append(out)
    publish(PUB,'gate',rows)
    publish(PUB,'gate_choices',selected)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
