"""Exploratory cross-fit of boundary votes. Use only frames excluded from the proposal."""
from pathlib import Path
import os
import numpy as np
import lz4.frame
from experiments.v3l_closure import forward,Lap,LAPS,verify,publish,ry
from splatgain.v3k_graph import bridge_consensus


def trial(n):
    r=Path(os.environ['COR'])
    root=r/'sg-v3k/odom'
    keys=r/f'sg-v3k/center/splits/{n}'
    verify(keys)
    frames=keys/'frames'
    K=np.load(keys/'K.npy')
    pair=[k for k in LAPS if k!=n]
    a,b=[Lap(root,frames,K,i) for i in pair]
    with np.load(root/f'bridge{a.n}{b.n}.npz') as bank:
        rows=[(i,j,X,v) for (i,j),X,v in zip(bank['ij'],bank['T'],bank['votes'],strict=True)
              if i in a.valid and j in b.valid]
    def view(i):
        v=lz4.frame.decompress((frames/str(i)).read_bytes())
        return np.frombuffer(v,'u1',count=921600).reshape(480,640,3),np.frombuffer(v,'<u2',offset=921600).reshape(480,640)*.001
    queries=[]
    for u in sorted(i for i in a.valid if LAPS[a.n][1]-16<=i<LAPS[a.n][1] and (frames/str(i)).is_file()):
        for v in sorted(i for i in b.valid if LAPS[b.n][0]<=i<LAPS[b.n][0]+16 and (frames/str(i)).is_file()):
            # Exclude both entire images, including all votes sharing just one endpoint.
            subset=[e for e in rows if e[0]!=u and e[1]!=v]
            M,info=bridge_consensus({**a.lookup,**b.lookup},a.ids[-1],b.ids[0],subset)
            if M is not None:
                queries.append((u,v,M,view(u),view(v)))
    result=[]
    for dx,dz,angle in [(0,0,0),(.25,0,0),(-.25,0,0),(.8,0,0),(-.8,0,0),(0,1,0),(0,-1,0),
                        (0,0,10),(0,0,-10),(0,0,25),(0,0,-25),(2,0,5)]:
        delta=np.eye(4)
        delta[:3,:3]=ry(np.deg2rad(angle))
        delta[:3,3]=[dx,0,dz]
        pairs=[]
        for u,v,M,A,B in queries:
            T=np.linalg.solve(a.lookup[u],a.T[-1])@M@delta@np.linalg.solve(b.T[0],b.lookup[v])
            score=min(forward(A,B,np.linalg.inv(T),K),forward(B,A,T,K))
            pairs.append((score,u,v))
        left,right=set(),set()
        for score,i,j in sorted(pairs,reverse=True):
            if score>=.12 and i not in left and j not in right:
                left.add(i)
                right.add(j)
        result.append(dict(fold=n,dx=dx,dz=dz,deg=angle,simulated=int(bool(dx or dz or angle)),
                    valid=len(queries),best=max([x[0] for x in pairs],default=0.),supports=len(left),
                    accepted=int(len(left)>=2)))
    print(n,result[0],sum(t['accepted'] for t in result[1:]),flush=True)
    return result


if __name__=='__main__':
    publish(Path('results/v3l'),'near',[r for k in LAPS for r in trial(k)])
