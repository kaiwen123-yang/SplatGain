"""Persistent equal-budget writes, with explicit independent site/action exchanges."""
from pathlib import Path
from argparse import ArgumentParser
from types import SimpleNamespace
from copy import copy
import json,tempfile
import numpy as np
import cv2
import torch
from experiments.v3h_learn_report import file_sha
from experiments.v3_map_seed import checkpoint
from experiments.v3b_learn_run import score
from experiments.v3i_learn_stream import Ledger
from experiments.v3j_learn_stream import SCENES
from experiments.v3j_learn_infer import decide
from experiments.v3k_train import SEEDS,load
from experiments.s9_report import save
from splatgain.v3_learn_data import packet,sensor_stream,write_ready
from splatgain.v3j_learn import ACTIONS,prepare,BUDGET
from splatgain.v3k_learn import ARMS,combine
from splatgain.seedmap import SeedMap

METHODS=('split','mlp','one','site','act','tied','local','tail','plain')
LABELS=[('direct',0)]+[(m,k) for k in SEEDS for m in METHODS]


def inference(arm,seed,device):
    if arm=='direct':return None,''
    key=arm if arm in ARMS else 'split'
    model=load(key,seed,device)
    return model,file_sha(Path('fit')/f'{key}_{seed}/model.pt')


def policy(arm,net,data,props):
    if net is None:
        result=combine(data,props,None,'direct')
        standard=decide('direct',None,data,props)
        if not torch.equal(result['act'],standard['act']):
            raise ValueError('changed direct reference')
        return result
    device=next(net.parameters()).device
    u,v=net({k:x.to(device) for k,x in data.items()})
    return combine(data,props,(u.cpu(),v.cpu()),'both' if arm in ARMS else arm)


@torch.no_grad()
def run(scene,arm,seed):
    track=Path('tracks')/(scene+'.csv')
    out=Path('maps')/scene/f'{arm}_{seed}'
    out.parent.mkdir(parents=True,exist_ok=True)
    net,digest=inference(arm,seed,'cuda')
    cfg=dict(scene=scene,arm=arm,seed=seed,model=digest,track=file_sha(track),
        policy=file_sha(Path('src/splatgain/v3k_learn.py')),writer=file_sha(Path(__file__)),budget=BUDGET)
    if out.exists():
        if json.loads((out/'done.json').read_text())!=cfg:raise ValueError('changed input')
        return
    stage=Path(tempfile.mkdtemp(dir=out.parent,prefix=out.name+'_'))
    trial=SeedMap(max_additions=3072)
    ledger=Ledger()
    events=[]
    old=None
    for i,frame in sensor_stream(Path('data'),scene,track,train=False):
        event=dict(index=i,integrated=int(frame is not None),sites=0,eligible=0,edits=0,
             **{k:0 for k in ACTIONS},changed_vs_direct=0,replaced_sites=0,common_swaps=0,points=len(trial.counts))
        if frame is not None:
            before=copy(trial)
            trial.update(frame)
            ids=np.arange(len(trial.counts))
            changed=np.flatnonzero(trial.counts[:len(before.counts)]!=before.counts)
            ledger.record(before,trial,changed,ids,len(ids))
            if old is not None:
                x=packet(before,trial,frame,old,sites=204)
                rev=ledger.revisions(trial,ids,x)
                data,props=prepare(x,rev)
                plan=policy(arm,net,data,props)
                direct=decide('direct',None,data,props)['act']
                act=plan['act']
                newsite=(act>0)&(direct==0)
                swap=(act>0)&(direct>0)&(act!=direct)
                if (arm=='act' and newsite.any()) or (arm=='site' and swap.any()):
                    raise ValueError('intervention leakage')
                trial,gather,stats=write_ready(trial,x,plan['points'],plan['logits'],max_splits=0,compact=True)
                if (not np.array_equal(gather.numpy(),ids) or stats['edited']!=BUDGET or
                    stats['split'] or stats['drop'] or not rev[plan['revoke'],9].bool().all()):
                    raise ValueError('stale state or unequal cost')
                ledger.restore(trial,ids,ids,x,SimpleNamespace(revoke=plan['revoke']))
                event.update(sites=len(act),eligible=int(rev[:,9].sum()),edits=stats['edited'],
                    changed_vs_direct=int((act!=direct).sum()),replaced_sites=int(newsite.sum()),
                    common_swaps=int(swap.sum()),**{v:int((act==j+1).sum()) for j,v in enumerate(ACTIONS)})
            old=frame
            event['points']=len(ids)
        events.append(event)
    del net,ledger
    checkpoint(stage/'map.npz',trial)
    save(stage/'events.csv',events)
    save(stage/'sealed.csv',[dict(scene=scene,arm=arm,seed=seed,track_sha=cfg['track'],
        output_sha=trial.fingerprint,points=len(trial.counts),writes=trial.frames,planned=len(events))])
    opts=SimpleNamespace(root=Path('data'),scene=scene,arm=arm,track=track,folder=stage,
                         reference=Path('v3h_maps')/scene/'seed',device='cpu')
    score(opts,trial)
    (stage/'done.json').write_text(json.dumps(cfg))
    stage.rename(out)
    print('published',scene,arm,seed,len(trial.counts),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('slot',type=int)
    p.add_argument('--slots',type=int,default=12)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.028)
    queue=[(s,m,k) for m,k in LABELS for s in SCENES]
    bins=[[] for _ in range(a.slots)]
    lengths=[0]*a.slots
    for item in queue:
        j=lengths.index(min(lengths))
        bins[j].append(item)
        lengths[j]+={'1_room':5,'1_desk':2,'1_desk2':2,'1_xyz':3}[item[0]]
    for item in bins[a.slot]:run(*item)
