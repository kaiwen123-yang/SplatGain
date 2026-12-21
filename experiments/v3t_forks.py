"""Recover each prefix from its measured stream, validate against v3p, branch and replay to h=4/8."""
import os,sys,hashlib,torch,cv2
from pathlib import Path
import numpy as np
from experiments.v3p_protocol import DATA,TRAIN,SCENES,read,publish,sequence,SeedMap,digest
from experiments.v3p_forks import request,ingest,additional
from experiments.v3l_score import measured,tensor
from scipy.spatial.transform import Rotation
from experiments.v3p_act import cached,apply,observe
from splatgain.v3p_rays import camera
from splatgain.v3r_policy import fit,accepted,charge,panel
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3t_options import options,NAMES

PUB=Path(__file__).resolve().parents[1]/'results/v3t'
SPEC=PUB.parent/'v3p/prefixes.csv'
BANK=DATA/'work'
def signature():
    return hashlib.sha256(''.join(digest(Path(p)) for p in [__file__,
        str(PUB.parents[1]/'src/splatgain/v3t_options.py'),str(SPEC)]).encode()).hexdigest()

def render_dense(state,fr):
    import gsplat
    g=state.field
    q=Rotation.from_matrix(g.orientation.numpy()).as_quat()[:,[3,0,1,2]]
    V=tensor(np.linalg.inv(fr.pose))[None]
    K=tensor(fr.K)[None]
    K[:,:2,2]+=.5
    h,w=fr.depth.shape
    assert (h,w)==(120,160)
    im,alpha,_=gsplat.rasterization(g.center.cuda(),tensor(q),g.log_scale.cuda().exp(),g.opacity_logit.cuda().sigmoid(),
        g.rgb.cuda(),V,K,w,h,packed=False,eps2d=.09,near_plane=.05,render_mode='RGB+ED',backgrounds=V.new_full((1,3),.05))
    z=torch.where(alpha[0,:,:,0]>=.5,im[0,:,:,3],0.).cpu().numpy()
    assert np.isfinite(z).all()
    valid,gt,edge=measured(fr)
    d=z[valid]
    hit=d>0
    diff=np.abs(d-gt)
    good=hit&(diff<=.10)
    cost=np.where(hit,diff.clip(max=1.),1.)
    return good,cost,edge

def future(state,p,out,later,others):
    now=apply(state,p.x,out)
    first=camera(later[0],out['delta'])
    traces=[]
    matched=born=0
    ids=p.x['ids'].numpy()
    for h,fr in enumerate(later,1):
        if h in (4,8):traces.append(render_dense(now,fr))
        if h==8:break
        old=now
        now=ingest(now,first if h==1 else fr)
        matched+=int((now.counts[ids]-old.counts[ids]).sum())
        born+=len(now.counts)-len(old.counts)
        if h==2:now,_=additional(now,others,fr,first)
    return traces,dict(matched=matched,births=born)

def region_delta(base,test):
    a,loss,edge=base
    b,alt,mask=test
    assert np.array_equal(edge,mask)
    out=[]
    for where in (edge,~edge):
        out.append([int((~a&b&where).sum()),int((a&~b&where).sum()),
                    float((loss[where]-alt[where]).sum()),int(where.sum()),int((a&where).sum())])
    return torch.tensor(out,dtype=torch.float64)

def label(state,p,fr,later):
    field=packed(state.field)
    w=visibility(field,p.x['ids'].numpy(),later[0])
    guard=panel(field,p,later[0],w)
    plans,params,q,eligible,cue=options(p,fr,later[0],w)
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
    others=request(state,p.x,later[1])
    trajectories=[future(state,p,out,later,others) for _,out in runs]
    targets=torch.stack([torch.stack([region_delta(x,y) for x,y in zip(trajectories[0][0],v,strict=True)])
                         for v,_ in trajectories])
    assert not targets[0,:,:,:3].any() and targets.isfinite().all()
    assert (targets[...,3:]==targets[0:1,...,3:]).all()
    return dict(labels=targets,cue=cue,eligible=eligible,plan=plans.to(torch.int8),keep=torch.stack([k for k,e in runs]).to(torch.int8),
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
            result=label(state,p,fr,[seq[k] for k in raw['later']])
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
            for h,u in zip((4,8),raw['labels'][j],strict=True):
                v=u.sum(0)
                records.append(dict(scene=s,index=i,role=r['role'],branch=a,h=h,valid=int(v[3]),edge=int(u[0,3]),base_good=int(v[4]),eligible=int(raw['eligible'][j]),
                    edge_fixed=int(u[0,0]),edge_harmed=int(u[0,1]),interior_fixed=int(u[1,0]),interior_harmed=int(u[1,1]),
                    corrected=int(v[0]),harm=int(v[1]),gain_m=float(v[2]),
                    proposed_children=int((raw['plan'][j]>=4).sum()),switched=d['switch'],
                    changed=int((raw['plan'][j]!=raw['plan'][0]).sum()),
                    retained_diff=int((raw['keep'][j]!=raw['keep'][0]).sum()),
                    children=int((raw['keep'][j]>=4).sum()),refined=d['refined'],
                    reassociations=raw['replay'][j]['matched'],births=raw['replay'][j]['births']))
    assert len(records)==5504
    publish(PUB,'forks',records)
    print('sealed',len(records),sig)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.03)
        make(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
