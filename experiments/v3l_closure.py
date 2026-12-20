"""Check a boundary consensus with RGB-D witnesses outside the proposal interval."""
import os,sys
from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import numpy as np
import lz4.frame
from scipy.spatial.transform import Rotation
from experiments.v3k_graph import Lap,bridge,build
from experiments.v3j_protocol import LAPS,verify
from experiments.v3j_independent import links
from experiments.v3h_stream_report import publish
from splatgain.v3k_graph import ry


def forward(source,target,transform,K):
    # Denominator includes source rays which disappear under an incorrect transform.
    rgb,z=source
    other,depth=target
    v,u=np.mgrid[6:474:8,6:634:8]
    z=z[v,u]
    ok=(z>.3)&(z<8.)
    x,y,d=u[ok],v[ok],z[ok]
    xyz=(np.column_stack([x,y,np.ones(len(x))])@np.linalg.inv(K).T)*d[:,None]
    world=xyz@transform[:3,:3].T+transform[:3,3]
    uv=world@K.T
    a,b=np.rint(uv[:,:2]/uv[:,2:3].clip(min=.1)).astype(int).T
    inside=(a>=0)&(a<640)&(b>=0)&(b<480)&(world[:,2]>.3)
    a,b=a[inside],b[inside]
    pred=world[inside,2]
    measured=depth[b,a]
    geom=(measured>.3)&(np.abs(pred-measured)<.075+.006*pred)
    color=np.abs(rgb[y[inside],x[inside]].astype('f')-other[b,a]).mean(1)<35.
    return float((geom&color).sum()/max(1,len(d)))


def witness(a,b,frames,K,M):
    # Each subtrack from 16 to 95 frames away is disjoint from the original
    # 16-frame boundary window. No held-out traversal or queries can enter.
    @lru_cache(None)
    def view(i):
        v=lz4.frame.decompress((frames/str(i)).read_bytes())
        return np.frombuffer(v,'u1',count=921600).reshape(480,640,3),np.frombuffer(v,'<u2',offset=921600).reshape(480,640)*.001
    hit=[]
    for j in range(4):
        lo,hi=16+20*j,36+20*j
        def choose(lap,last):
            base=LAPS[lap.n][1]-1 if last else LAPS[lap.n][0]
            opts=[i for i in lap.valid if lo<=abs(i-base)<hi and (frames/str(i)).is_file()]
            return sorted(opts,key=lambda i:abs(abs(i-base)-(lo+hi)/2.))[:2]
        scores=[]
        for u in choose(a,True):
            for v in choose(b,False):
                T=np.linalg.solve(a.lookup[u],a.T[-1])@M@np.linalg.solve(b.T[0],b.lookup[v])
                scores.append(min(forward(view(u),view(v),np.linalg.inv(T),K),forward(view(v),view(u),T,K)))
        hit.append(float(np.median(scores)) if scores else 0.)
    return hit


def gaps(observations):
    # Five long, consecutive intervals (unlike interleaved v3k folds).
    for k,ix in enumerate(np.array_split(np.argsort([q[0] for q in observations]),5)):
        excluded=[observations[i] for i in ix]
        w=np.array([e[:2] for e in excluded])
        use=[r for r in observations if np.all((np.asarray(r[:2])<w.min(0)-24)|(np.asarray(r[:2])>w.max(0)+24))]
        if len(use)<5:raise ValueError('insufficient kept observations')
        yield k,use,excluded


def run(n):
    r=Path(os.environ['COR'])
    root=r/'sg-v3k/odom'
    keys=r/f'sg-v3k/center/splits/{n}'
    verify(keys)
    frames=keys/'frames'
    reg=r/'sg-v3j/independent'
    K=np.load(keys/'K.npy')
    pair=[k for k in LAPS if k!=n]
    a,b=[Lap(root,frames,K,i) for i in pair]
    obs=[v for v in links(reg,*pair) if v[0] in a.valid and v[1] in b.valid]
    M,info=bridge(root,a,b)
    if M is None:raise ValueError('v3k had no bridge')
    tests=[]
    for dx,dz,angle in [(0,0,0),(.25,0,0),(-.25,0,0),(.8,0,0),(-.8,0,0),(0,1,0),(0,-1,0),
                        (0,0,10),(0,0,-10),(0,0,25),(0,0,-25),(2,0,5)]:
        # One common rigid perturbation after collapse, i.e. even unanimous
        # proposal votes alone cannot distinguish these constructed alternatives.
        delta=np.eye(4)
        delta[:3,:3]=ry(np.deg2rad(angle))
        delta[:3,3]=[dx,0,dz]
        candidate=M@delta
        hits=witness(a,b,frames,K,candidate)
        accept=sum(v>=.12 for v in hits)>=2
        tests.append(dict(fold=n,dx=dx,dz=dz,deg=angle,simulated=int(bool(dx or dz or angle)),
                          accepted=int(accept),**{f'block_{i}':u for i,u in enumerate(hits)}))
        if (dx,dz,angle)==(.8,0,0):wrong=candidate
    out=Path('results/v3l')
    publish(out,f'boundary_{n}',tests)
    print(n,'witness',tests[0],sum(t['accepted'] for t in tests[1:]),flush=True)
    results=[]
    for k,train,test in gaps(obs):
        for name,T in [('absent',None),('measured',M),('synthetic',wrong)]:
            def proposal(root,x,y):
                return T,info
            poses,_=build(deepcopy(a),deepcopy(b),root,reg,T is not None,observations=train,connector=proposal)
            for rank,(i,j,D,_) in enumerate(test):
                e=np.linalg.solve(poses[i]@D,poses[j])
                results.append(dict(fold=n,block=k,rank=rank,mode=name,kept=len(train),
                               error_m=np.linalg.norm(e[:3,3]),
                               angle_deg=np.degrees(Rotation.from_matrix(e[:3,:3]).magnitude())))
        print(n,'gap',k,len(train),len(test),flush=True)
    if len(results)!=3*len(obs):raise ValueError('incomplete blocks')
    publish(out,f'gaps_{n}',results)


if __name__=='__main__':run(int(sys.argv[1]))
