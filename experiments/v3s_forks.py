"""Recover each prefix from its measured stream, validate against v3p, branch and replay to h=4/8."""
import os,sys,hashlib,torch,cv2
from pathlib import Path
import numpy as np
from experiments.v3p_protocol import DATA,TRAIN,SCENES,read,publish,sequence,SeedMap,digest
from experiments.v3p_forks import request,support,replay,contrast
from experiments.v3p_act import cached,apply,observe
from splatgain.v3p_rays import camera
from splatgain.v3r_policy import fit,accepted,charge,panel
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3s_options import choices,NAMES

PUB=Path(__file__).resolve().parents[1]/'results/v3s'
SPEC=PUB.parent/'v3p/prefixes.csv'
BANK=DATA/'work'
def signature():
    return hashlib.sha256(''.join(digest(Path(p)) for p in [__file__,
        str(PUB.parents[1]/'src/splatgain/v3s_options.py'),str(SPEC)]).encode()).hexdigest()

def label(state,p,seq,later):
    field=packed(state.field)
    w=visibility(field,p.x['ids'].numpy(),later[0])
    guard=panel(field,p,later[0],w)
    plans,params,q=choices(p)
    # Freeze every alternative at t+1. The review uses t+2 but no outcome from 4 or 8.
    runs=[]
    for plan,par in zip(plans,params,strict=True):
        trial=fit(p,'ddd',plan,par,guard)
        mid=camera(later[0],trial['delta'])
        obs=observe(state,apply(state,p.x,trial),p.x,mid,later[1])
        keep=accepted(p,'ddd',None,plan,obs)
        assert charge(keep)==48 and ((keep<0)|(keep==plan)).all()
        edit=fit(p,'ddd',keep,par,guard)
        runs.append((keep,edit))
    views=support(state,p.x,later)
    others=request(state,p.x,later[1])
    trajectories=[replay(state,p,out,later,views,others) for _,out in runs]
    targets=torch.stack([contrast(trajectories[0][0],v) for v,_ in trajectories])
    assert torch.equal(targets[0,:,:6],torch.zeros_like(targets[0,:,:6]))
    assert (targets[:,:,6]==targets[0:1,:,6]).all() and targets.isfinite().all()
    return dict(labels=targets,plan=plans.to(torch.int8),keep=torch.stack([k for k,e in runs]).to(torch.int8),
                delta=torch.stack([e['pose'] for k,e in runs]),audit=[e['audit'] for k,e in runs],
                replay=[t for _,t in trajectories])

@torch.inference_mode()
def make(scene,part,shards):
    assert 0<=part<shards and scene in SCENES
    sig=signature()
    rows=[r for r in read(SPEC) if r['scene']==scene][part::shards]
    todo={int(r['index']):r for r in rows}
    stamp,seq=sequence(scene)
    folder=BANK/scene
    folder.mkdir(parents=True,exist_ok=True)
    state=SeedMap(max_additions=3072)
    done=0
    for i,fr in seq.items():
        state.update(fr)
        if i not in todo:continue
        path=folder/f'{i}.pt'
        ref=todo[i]
        assert state.fingerprint==ref['state'] and ref['track']==stamp
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            assert saved['source']==sig and saved['prefix']==ref['state']
        else:
            raw=torch.load(DATA/f'prefix/{scene}/{i}.pt',weights_only=True,map_location='cpu')
            assert raw['meta']['role']==ref['role'] and raw['meta']['state']==ref['state']
            p=cached(scene,i,raw)
            ids=p.x['ids']
            assert ids.unique().numel()==204 and torch.equal(packed(state.field)[ids],p.x['p'])
            assert hashlib.sha256(ids.numpy().tobytes()+p.src.numpy().tobytes()).hexdigest()==ref['source']
            assert raw['later']==list(seq)[list(seq).index(i)+1:list(seq).index(i)+9]
            result=label(state,p,seq,[seq[k] for k in raw['later']])
            tmp=path.with_suffix('.partial')
            torch.save(dict(source=sig,prefix=ref['state'],**result),tmp)
            os.replace(tmp,path)
        done+=1
        print(scene,part,done,len(todo),i,flush=True)
        if done==len(todo):break
    assert done==len(todo)

def collect():
    records=[]
    sig=signature()
    rows=read(SPEC)
    assert len(rows)==344 and len({(r['scene'],r['index']) for r in rows})==344
    for r in rows:
        s,i=r['scene'],int(r['index'])
        raw=torch.load(BANK/f'{s}/{i}.pt',weights_only=True,map_location='cpu')
        assert raw['source']==sig and raw['prefix']==r['state']
        assert r['role']=='diagnostic' or s in TRAIN
        for j,a in enumerate(NAMES):
            assert charge(raw['plan'][j])==64 and charge(raw['keep'][j])==48
            d=raw['audit'][j]
            for h,v in zip((4,8),raw['labels'][j],strict=True):
                records.append(dict(scene=s,index=i,role=r['role'],branch=a,h=h,valid=int(v[6]),
                    corrected=int(v[0]),harm=int(v[1]),gain_m=float(v[2]-v[3]),gain_rgb=float(v[4]-v[5]),
                    changed=int((raw['plan'][j]!=raw['plan'][0]).sum()),
                    retained_diff=int((raw['keep'][j]!=raw['keep'][0]).sum()),
                    children=int((raw['keep'][j]>=4).sum()),refined=d['refined'],
                    reassociations=raw['replay'][j]['matched'],births=raw['replay'][j]['births']))
    assert len(records)==4128
    publish(PUB,'forks',records)
    print('sealed',len(records),sig)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    else:make(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
