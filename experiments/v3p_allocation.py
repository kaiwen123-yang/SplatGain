"""Unforced child counts and changes caused by an independent-region pose check."""
import os,json
from pathlib import Path
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest

COR=Path(os.environ['COR'])


def main():
    flags=[]
    for n in (1,2,3):
        root=COR/f'maps/{n}'
        with np.load(root/'maps/freebirth/edit.npz') as x:
            offered=x['actions']
            final=x['kept']
        for r in read(root/'variable_decisions.csv'):
            a=r['arm']
            d=root/'maps'/a
            z=root/'vis'/a
            m=json.loads((z/'rendered.json').read_text())
            assert digest(d/'field.npz')==m['model'] and m['arm']==a and m['fold']==n
            with np.load(d/'edit.npz') as v:
                old,new=v['actions'],v['kept']
                assert np.all((new==old)|(new==-1))
                births=(new>=4).sum(1)
                assert np.all(2*(new>=0).sum(1)+births==48)
                assert np.all(2*(old>=0).sum(1)+(old>=4).sum(1)==64)
                assert np.all((v['parents']>=0).sum(1)==births)
                if a=='adaptive':assert np.array_equal(offered,old)
                assert len(births)==int(r['blocks']) and births.sum()==int(r['new'])
                avg=1000*.003*np.linalg.norm(v['pose'][:,:3],axis=1)
                pose=int((np.linalg.norm(v['pose'],axis=1)>1.e-7).sum())
                active=int((np.linalg.norm(v['stage'],axis=1)>1.e-7).sum())
            frames=read(z/'scores.csv')
            counts={t:sum(int(q[t]) for q in frames) for t in ['valid','ok10','recovered','damaged']}
            flags.append(dict(fold=n,arm=a,blocks=len(births),old=int(r['old']),new=int(births.sum()),
                    no_birth=int((births==0).sum()),four_or_more=int((births>=4).sum()),max_child=int(births.max()),
                    initial_camera=active,final_camera=pose,mean_mm=avg.mean(),
                    different_from_freebirth=int((new!=final).any(1).sum()),**counts))
    publish(Path('results/v3p'),'child_allocation',flags)
    for a in sorted(set(r['arm'] for r in flags)):
        sub=[r for r in flags if r['arm']==a]
        print(a,*[sum(r[t] for r in sub) for t in ['old','new','no_birth','final_camera','different_from_freebirth','ok10']])


if __name__=='__main__':main()
