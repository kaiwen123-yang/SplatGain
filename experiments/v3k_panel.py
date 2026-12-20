"""Matched fr1 multi-step intervention tests. Freeze all plans before scoring future observations."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
import torch
from experiments.v3h_learn_train import atomic
from experiments.v3h_learn_report import file_sha
from experiments.v3h_stream_report import publish,read
from experiments.v3i_learn_infer import packets
from experiments.v3j_learn_infer import decide
from experiments.v3j_learn_train import load as v3j
from experiments.v3k_stream import LABELS,inference,policy
from experiments.v3k_train import SEEDS
from experiments.v3k_forks import intervene,rollout,panel,load
from splatgain.seedmap import SeedMap
from splatgain.v3j_learn import BUDGET,prepare
from splatgain.v3_learn_data import packed,sensor_stream

CONDITIONS=LABELS+[('v3j',s) for s in SEEDS]


def inputs():
    return {(s,i):(v['x'],v['revision']) for (s,i,mm),v in packets(Path('dev.pt'),Path('sources')).items() if mm==0}


@torch.no_grad()
def freeze(old):
    data=inputs()
    common={k:prepare(x,y) for k,(x,y) in data.items()}
    plans={}
    for method,seed in CONDITIONS:
        if method=='v3j':
            m=v3j(old/'fit'/f'joint_{seed}/model.pt','cuda')
            actions={k:decide('joint',m,d,p)['act'] for k,(d,p) in common.items()}
        else:
            m,_=inference(method,seed,'cuda')
            actions={k:policy(method,m,d,p)['act'] for k,(d,p) in common.items()}
        if any((act>0).sum()!=BUDGET for act in actions.values()):raise ValueError('unmatched budget')
        plans[method,seed]=actions
    atomic(plans,Path('panel/plans.pt'))
    print('sealed',len(data),len(plans),file_sha(Path('panel/plans.pt')),flush=True)


@torch.no_grad()
def evaluate(slot,slots,extended=False):
    data=inputs()
    plans=load(Path('panel/plans.pt'))
    if set(plans)!=set(CONDITIONS):raise ValueError('missing policy')
    for scene in ('desk','xyz'):
        track=Path('tracks')/f'1_{scene}.csv'
        stream=dict(sensor_stream(Path('data'),'1_'+scene,track,train=False))
        src=load(Path('sources')/(scene+'.pt'))
        location=Path('frozen')/scene
        for row in read(location/'manifest.csv')[slot::slots]:
            i=int(row['index'])
            model=SeedMap.load(location/f'map_{i}.npz')
            x,rev=data[scene,i]
            ids=x['ids'].numpy()
            if (model.fingerprint!=row['input_sha'] or row['track_sha']!=file_sha(track)
                    or sha256(ids.tobytes()).hexdigest()!=row['ids_sha']
                    or not torch.equal(packed(model.field)[ids],x['p'])):
                raise ValueError('different state')
            limit=32 if extended else 8
            steps=[k for k,f in stream.items() if k>i and f is not None][:limit]
            if extended and len(steps)<32:continue
            if not steps:raise ValueError('missing future')
            later=[stream[k] for k in steps]
            views=panel(model,x,later,(1,2,4,8,16,32) if extended else (1,2,4,8))
            base,changes,quality=rollout(model,views,later,ids)
            features,props=prepare(x,rev)
            direct=plans['direct',0][scene,i]
            result=[]
            for (name,seed),policy_table in plans.items():
                if extended and name not in ('direct','split','mlp','one','v3j','act','site','tied'):continue
                act=policy_table[scene,i]
                if not features['valid'][act>0,act[act>0]-1].all():raise ValueError('illegal action')
                branch=intervene(model,x,props,act-1,src[i]['prior'])
                z,m,metrics=rollout(branch,views,later,ids)
                for a,(step,rays,hits,err,ok,sse) in enumerate(metrics):
                    if quality[a][1]!=rays:raise ValueError('ray mismatch')
                    valid=views[a][-1]['inside'].bool()&(views[a][-1]['obs'][...,3]>.12)
                    support=valid.any(-1)
                    delta=(base[a]-z[a])[support]
                    result.append(dict(scene=scene,prefix=i,arm=name,seed=seed,step=step,
                        witness=steps[step-1],edits=int((act>0).sum()),selected_change=int(((act>0)&(direct==0)).sum()),
                        common_change=int(((act>0)&(direct>0)&(act!=direct)).sum()),
                        association_flip=int((m[:step-1]!=changes[:step-1]).sum()),rays=rays,
                        hits=hits,abs_m=err,ok10=ok,sse=sse,seen=int(support.sum()),gain=float(delta.sum())))
            publish(Path('long' if extended else 'panel'),f'{scene}_{i}',result)
            print('done',scene,i,len(steps),len(result),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('job')
    p.add_argument('--old',type=Path,default=Path('../SplatGain-v3j-learn'))
    p.add_argument('--slots',type=int,default=4)
    p.add_argument('--extended',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    Path('panel').mkdir(exist_ok=True)
    if a.job=='freeze':freeze(a.old)
    else:evaluate(int(a.job),a.slots,a.extended)
