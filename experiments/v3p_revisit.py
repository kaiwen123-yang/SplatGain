"""Post-registration training control. Collect labels on the actual completed policy's own trajectories."""
from pathlib import Path
from hashlib import sha256
import json,os,sys,time
import torch,numpy as np,cv2
from experiments.v3p_protocol import DATA,PUB,TRAIN,sequence,read,publish,features,ingest,record,SeedMap,Origins,Ledger,digest,atomic
from experiments.v3p_stream import policy,settle,model,SEEDS
from experiments.v3p_act import apply,observe,commit_sources
from experiments.v3p_forks import intervene
from splatgain.v3p_rays import packet,camera
from splatgain.v3p_solve import realize,initial,proposal


@torch.no_grad()
def sequence_run(s,a,k,net,sha):
    assert s in TRAIN and a in ('coupled','mlp')
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    stamp,seq=sequence(s)
    ids=list(seq)
    goals=set(np.array([t for t in range(1,len(ids)-8,2)])[np.linspace(0,len(range(1,len(ids)-8,2))-1,24,dtype=int)])
    assert len(goals)==24
    control=DATA/f'maps/{s}/{a}_{k}'
    output=DATA/f'revisit/{a}_{k}/{s}'
    output.mkdir(parents=True,exist_ok=True)
    chain=[]
    for t,i in enumerate(ids):
        if t>1 and t%2==0:continue
        before=state
        fr=seq[i]
        state=ingest(before,fr)
        record(ledger,before,state)
        book.record(before,state,i)
        if t==0:
            prev=fr
            continue
        mid=seq[ids[t+1]] if t+1<len(ids) else None
        end=seq[ids[t+2]] if t+2<len(ids) else None
        tail=end is None
        raw=features(ledger,book,before,state,fr,prev)
        p=packet(state,raw,mid)
        if tail:p.inputs['allow'].zero_()
        plan,par=policy(p,net,a)
        stage=realize(p,plan,par,tail)
        live=apply(state,p.x,stage)
        if tail:keep,final=plan,stage
        else:
            obs=observe(state,live,p.x,camera(mid,stage['delta']),end)
            keep,merit=settle(p,net,a,plan,obs)
            final=realize(p,keep,par)
        if t in goals:
            future=ids[t+1:t+9]
            meta=dict(scene=s,index=i,role='revisit',state=state.fingerprint,track=stamp,
                      arm=a,seed=k,model=sha)
            where=output/f'{i}.pt'
            if where.exists():
                data=torch.load(where,map_location='cpu',weights_only=True)
                assert data['meta']==meta and torch.equal(data['plan'],plan) and torch.equal(data['keep'],keep)
            else:
                rng=np.random.default_rng([9370,TRAIN.index(s),i])
                raw.update(meta=meta,later=future)
                scores=net({name:x.cuda() for name,x in p.inputs.items()})[0].cpu()
                data=intervene(state,p,raw,[seq[q] for q in future],plan,par,scores,stage,obs,keep,merit,rng)
                assert torch.equal(data['visible'][:,:,0].sum(1),(plan>=0).float())
                atomic(data,where)
            print(s,a,k,i,len(data['jobs']),flush=True)
        chain.append(dict(index=i,source=sha256(p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest(),
                   offer=sha256(plan.numpy().tobytes()).hexdigest(),accepted=sha256(keep.numpy().tobytes()).hexdigest()))
        state=apply(state,p.x,final)
        commit_sources(ledger,book,p.x,final)
        if mid is not None:
            prev=camera(mid,final['delta'])
            old=state
            state=ingest(old,prev)
            record(ledger,old,state)
            book.record(old,state,ids[t+1])
    assert len(list(output.glob('*.pt')))==24
    publish(output,'decisions',chain)
    stamp=dict(scene=s,arm=a,seed=k,model=sha,windows=len(chain),map_sha=state.fingerprint,
               log=digest(output/'decisions.csv'))
    (output/'complete.json').write_text(json.dumps(stamp))
    print('trace complete',s,a,k,flush=True)


def run(tag):
    a,seed=tag.split('_')
    k=int(seed)
    net,w=model(a,k)
    for s in ('2_xyz','3_long_office_household','2_desk'):
        if not (DATA/f'revisit/{tag}/{s}/complete.json').exists():sequence_run(s,a,k,net,w)


def verify():
    rows=[]
    for a in ['coupled','mlp']:
        for k in SEEDS:
            for s in TRAIN:
                z=DATA/f'revisit/{a}_{k}/{s}'
                base=DATA/f'maps/{s}/{a}_{k}'
                v=json.loads((z/'complete.json').read_text())
                original=json.loads((base/'done.json').read_text())
                assert v['map_sha']==original['output_sha'] and v['model']==original['model']
                assert digest(z/'decisions.csv')==v['log']
                for x,y in zip(read(z/'decisions.csv'),read(base/'events.csv'),strict=True):
                    assert all(x[q]==y[q] for q in ('source','index','offer','accepted'))
                rows.append(v)
    publish(PUB,'revisit_traces',rows)
    print('exact histories',len(rows),sum(v['windows'] for v in rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='verify':verify()
    else:run(sys.argv[1])
