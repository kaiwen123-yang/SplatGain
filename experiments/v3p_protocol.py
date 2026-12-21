"""Measured prefixes. Cameras available at t+1 are separate from the later t+2 review."""
from pathlib import Path
from hashlib import sha256
import os,sys
import torch,cv2,numpy as np
from experiments.v3o_stream import SeedMap,Origins,Ledger,SCENES,TRAIN,ingest,record,sensor_stream,digest
from experiments.v3k_forks import frames,atomic
from experiments.v3h_stream_report import read,publish
from splatgain.v3n_surface import choose
from splatgain.v3_learn_data import packed,visibility

DATA=Path(os.environ['DATA'])
PUB=Path(__file__).resolve().parents[1]/'results/v3p'


def sequence(s):
    stamp=digest(DATA/f'tracks/{s}.csv')
    seq={i:fr for i,fr in sensor_stream(DATA/'data',s,DATA/f'tracks/{s}.csv',train=s in TRAIN) if fr is not None}
    return stamp,seq


def features(ledger,book,before,state,fr,prev):
    x,src,geo=choose(before,state,fr,prev,book)
    rev=ledger.revisions(state,np.arange(len(state.counts)),x)
    assert x['ids'].unique().numel()==204
    present=(src[:,0]>=0)&(src[:,1]>=0)&(src[:,0]!=src[:,1])
    assert present.sum()>=32
    return dict(x=x,src=torch.from_numpy(src),rev=rev,prior=ledger.store[x['ids'],:6].clone())


def build(s):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    stamp,seq=sequence(s)
    goals=set()
    if s in TRAIN:
        old,mem=frames(s,DATA)
        assert stamp==old and list(mem)==list(seq)
        for k in seq:
            assert np.array_equal(seq[k].pose,mem[k].pose) and np.array_equal(seq[k].depth,mem[k].depth)
        idx=read(DATA/f'cache/{s}/checked.csv')
        assert len(idx)==96 and all(v['track_sha']==stamp for v in idx)
        goals={int(r['index']) for r in idx}
    keys=list(seq)
    original=goals.copy()
    if s in TRAIN:
        # Keep 96 decisions per training sequence, every one with a real eighth observation.
        goals=original.intersection(keys[1:-8])
        extra=[k for k in keys[1:-8] if k not in original]
        goals.update(extra[len(extra)-(96-len(goals)):])
        assert len(goals)==96
    other=[i for i,k in enumerate(keys) if k not in goals|original and 1<=i<len(keys)-8]
    held={keys[other[i]] for i in np.linspace(0,len(other)-1,8,dtype=int)}
    assert len(held)==8 and not held&goals
    state=SeedMap(max_additions=3072)
    ledger,book=Ledger(),Origins()
    rows=[]
    base=DATA/'prefix'/s
    base.mkdir(parents=True,exist_ok=True)
    for t,i in enumerate(keys):
        prev=state
        state=ingest(prev,seq[i])
        record(ledger,prev,state)
        book.record(prev,state,i)
        if i not in goals|held:continue
        assert t>=1 and t+8<len(keys)
        payload=features(ledger,book,prev,state,seq[i],seq[keys[t-1]])
        src,x=payload['src'],payload['x']
        legal=(src[:,0]>=0)&(src[:,1]>=0)&(src[:,0]!=src[:,1])
        assert (src[legal]<=i).all()
        later=keys[t+1:t+9]
        assert min(later)>i
        target=base/f'{i}.npz'
        if not target.exists():
            tmp=base/f'{i}.part'
            state.save(tmp)
            tmp.rename(target)
        key=state.fingerprint
        assert SeedMap.load(target).fingerprint==key
        rec=dict(scene=s,index=i,role='fit' if i in goals else 'diagnostic',replacement=int(i in goals-original),pairs=int(legal.sum()),n=len(state.counts),
                 support=len(later),state=key,source=sha256(x['ids'].numpy().tobytes()+src.numpy().tobytes()).hexdigest(),track=stamp)
        atomic(dict(**payload,meta=rec,later=later),base/f'{i}.pt')
        rows.append(rec)
        if len(rows)%16==0:print(s,len(rows),flush=True)
    assert len(rows)==len(held)+len(goals)
    seal,=read(DATA/f'scores/{s}/plain_0/summary.csv')
    assert state.fingerprint==seal['map_sha']
    publish(DATA/'output','prefix_'+s,rows)
    print('sealed',s,len(rows),min(x['pairs'] for x in rows),flush=True)


def get(s,i,role):
    root=DATA/f'prefix/{s}'
    if role=='fit' and s not in TRAIN:raise ValueError('forbidden training input')
    rec=torch.load(root/f'{i}.pt',map_location='cpu',weights_only=True)
    state=SeedMap.load(root/f'{i}.npz')
    r=rec['meta']
    assert r['state']==state.fingerprint and r['scene']==s and r['index']==i and r['role']==role
    x=rec['x']
    assert torch.equal(packed(state.field)[x['ids']],x['p'])
    return state,rec


def collect():
    rows=sum([read(DATA/f'output/prefix_{s}.csv') for s in SCENES],[])
    assert len(rows)==344 and sum(r['role']=='fit' for r in rows)==288
    assert all(r['scene'] in TRAIN for r in rows if r['role']=='fit')
    assert len({(r['scene'],r['index']) for r in rows})==len(rows)
    publish(PUB,'prefixes',rows)
    print('prefixes',len(rows),'minimum distinct pairs',min(int(r['pairs']) for r in rows))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:build(sys.argv[1])
