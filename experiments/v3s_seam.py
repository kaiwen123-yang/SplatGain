"""Two retained traversal estimates. Weight chosen without testing a held link or its endpoint buffer."""
from copy import deepcopy
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3q_loop import ROOT,LINK,OUT,errors,links,Lap,build,folds,bridge_consensus,read,publish,LAPS
from experiments.v3s_forks import PUB

MIX=np.linspace(0.,1.,5)
def blend(a,b,alpha,ids):
    if b is None or not alpha:return a
    if alpha==1:return b
    ix=sorted(ids)
    A,B=(np.stack([x[i] for i in ix]) for x in (a,b))
    D=A.copy()
    D[:,:3,3]+=alpha*(B[:,:3,3]-A[:,:3,3])
    z=Rotation.from_matrix(B[:,:3,:3]@A[:,:3,:3].transpose(0,2,1)).as_rotvec()
    D[:,:3,:3]=Rotation.from_rotvec(alpha*z).as_matrix()@A[:,:3,:3]
    return dict(zip(ix,D,strict=True))

def pick(cost):
    if len(cost)<3:return 0
    regret=cost-np.min(cost,axis=1,keepdims=True)
    # Minimize the largest mean regret after leaving out one inner block. Smallest alpha wins ties.
    risk=(regret.sum(0)[None]-regret)/(len(regret)-1)
    return int(np.argmin(risk.max(0)))

def run(n):
    folder=ROOT/f'center/splits/{n}'
    odom=ROOT/'odom'
    a,b=[Lap(odom,folder/'frames',np.load(folder/'K.npy'),i) for i in LAPS if i!=n]
    bank=[r for r in links(LINK,a.n,b.n) if r[0] in a.valid and r[1] in b.valid]
    rows=[];decisions=[]
    def estimate(fit,banned):
        reserved=np.array([r[:2] for r in banned])
        def outside(i,j):return bool((np.abs(reserved-[i,j])>24).all())
        assert all(outside(i,j) and i%8!=4 and j%8!=4 for i,j,_,_ in fit)
        def seam(root,x,y):
            with np.load(root/f'bridge{x.n}{y.n}.npz') as f:
                cand=[(i,j,T,v) for (i,j),T,v in zip(f['ij'],f['T'],f['votes'],strict=True)
                    if i in x.valid and j in y.valid and outside(i,j)]
            return bridge_consensus({**x.lookup,**y.lookup},x.ids[-1],y.ids[0],cand)
        def solve(k):return build(deepcopy(a),deepcopy(b),odom,LINK,k,observations=fit,connector=seam)[0]
        u=solve(False)
        try:v=solve(True)
        except ValueError as exc:
            if str(exc)!='unverified boundary':raise
            v=None
        return u,v
    ref={(int(z['block']),int(z['local_index']),z['method']):float(z['meters'])
         for z in read(PUB.parent/'v3r/loop_blocks.csv') if int(z['held'])==n}
    for block,train,test in folds(bank):
        costs=[]
        times=np.array([i//256 for i,_,_,_ in train])
        for t in np.unique(times):
            val=[edge for edge,j in zip(train,times) if j==t]
            omit=np.array([e[:2] for e in val])
            use=[e for e in train if (abs(omit-e[:2])>24).all()]
            if len(use)<5:continue
            raw,alt=estimate(use,val+test)
            if alt is None:continue
            def inner(alpha):
                d,deg=errors(blend(raw,alt,alpha,{i for e in val for i in e[:2]}),val)
                return np.median(np.hypot(d,2*np.deg2rad(deg)))
            costs.append([inner(alpha) for alpha in MIX])
        raw,alt=estimate(train,test)
        chosen=pick(np.asarray(costs)) if alt is not None else 0
        decisions.append(dict(held=n,block=block,train=len(train),inner=len(costs),alpha=MIX[chosen],valid=int(alt is not None)))
        for j,alpha in enumerate(MIX):
            pose=blend(raw,alt,alpha,{i for e in test for i in e[:2]})
            d,h=errors(pose,test)
            for k,(dist,angle) in enumerate(zip(d,h,strict=True)):
                if j in (0,4):assert abs(ref[block,k,'graph' if not j else 'seam']-dist)<1.e-7
                rows.append(dict(held=n,block=block,local_index=k,alpha=alpha,selected=int(chosen==j),meters=dist,degrees=angle))
        print(decisions[-1],flush=True)
    publish(OUT,f'blend_{n}',rows)
    publish(OUT,f'choice_{n}',decisions)

def collect():
    detail=sum([read(OUT/f'blend_{n}.csv') for n in LAPS],[])
    selected=sum([read(OUT/f'choice_{n}.csv') for n in LAPS],[])
    assert len(detail)==670 and len(selected)==15
    agg=[]
    for n,k in zip(LAPS,[48,49,37]):
        for t in ['chosen',*MIX]:
            r=[x for x in detail if int(x['held'])==n and
                (int(x['selected']) if t=='chosen' else float(x['alpha'])==t)]
            assert len(r)==k==len({(x['block'],x['local_index']) for x in r})
            d,h=(np.array([float(x[q]) for x in r]) for q in ('meters','degrees'))
            agg.append(dict(held=n,method=t,checked=k,median_m=np.median(d),p90_m=np.percentile(d,90),
                            below20_pct=(d<.2).mean()*100,median_deg=np.median(h)))
            if t=='chosen':print(agg[-1])
    publish(PUB,'seam',agg)
    publish(PUB,'seam_folds',selected)
    publish(PUB,'seam_errors',detail)

if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
