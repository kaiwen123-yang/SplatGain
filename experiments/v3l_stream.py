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

from experiments.v3i_learn_stream import Ledger
import os,time,fcntl
from experiments.v3l_external import SCENES
from splatgain.v3_learn_data import TRAIN
from experiments.v3l_train import SEEDS,load
from splatgain.v3l_learn import ARMS,packet as observed
from experiments.v3l_exchange import EXCHANGES,exchange
from experiments.v3j_learn_infer import decide

from experiments.s9_report import save
from splatgain.v3_learn_data import packet,sensor_stream,write_ready
from splatgain.v3j_learn import ACTIONS,prepare,BUDGET
from splatgain.v3k_learn import combine
from splatgain.seedmap import SeedMap

METHODS=('split',*ARMS)
LABELS=[('direct',0)]+[(m,k) for k in SEEDS for m in METHODS]


def inference(arm,seed,device):
    if arm=='direct':return None,''
    if arm=='split':
        from experiments.v3h_stream_report import read
        from splatgain.v3k_learn import Policy
        p=Path(os.environ['OLD'])/f'fit/split_{seed}/model.pt'
        digest=file_sha(p)
        row,=[r for r in read(Path(__file__).resolve().parents[1]/'results/v3k/learn/models.csv')
              if r['arm']=='split' and int(r['seed'])==seed]
        if row['model']!=digest:raise ValueError('wrong v3k weights')
        ch=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        net=Policy(**ch['cfg']['network'])
        net.load_state_dict(ch['state'])
        return net.eval().to(device),digest
    return load(arm,seed,device),file_sha(Path('fit')/f'{arm}_{seed}/model.pt')


def policy(arm,net,data,props):
    if net is None:
        result=combine(data,props,None,'direct')
        standard=decide('direct',None,data,props)
        if not torch.equal(result['act'],standard['act']):
            raise ValueError('changed direct reference')
        return result
    device=next(net.parameters()).device
    u,v=net({k:x.to(device) for k,x in data.items()})
    if arm in EXCHANGES:return exchange(arm,data,props,(u.cpu(),v.cpu()))
    return combine(data,props,(u.cpu(),v.cpu()),'both')


@torch.no_grad()
def run(scene,arm,seed):
    track=Path('tracks')/(scene+'.csv')
    out=Path('maps')/scene/f'{arm}_{seed}'
    out.parent.mkdir(parents=True,exist_ok=True)
    label=arm.split('_')[0] if arm in EXCHANGES else arm
    net,digest=inference(label,seed,'cuda')
    cfg=dict(scene=scene,arm=arm,seed=seed,model=digest,track=file_sha(track),
        policy=file_sha(Path('src/splatgain/v3l_learn.py')),writer=file_sha(Path(__file__)),budget=BUDGET)
    if arm in EXCHANGES:cfg['exchange']=file_sha(Path('experiments/v3l_exchange.py'))
    if out.exists():
        if json.loads((out/'done.json').read_text())!=cfg:raise ValueError('changed input')
        return
    stage=Path(tempfile.mkdtemp(dir=out.parent,prefix=out.name+'_'))
    trial=SeedMap(max_additions=3072)
    ledger=Ledger()
    events=[]
    old=None
    for i,frame in sensor_stream(Path('data'),scene,track,train=scene in TRAIN):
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
                data,props=observed(x,rev)
                plan=policy(arm,net,data,props)
                direct=decide('direct',None,data,props)['act']
                act=plan['act']
                newsite=(act>0)&(direct==0)
                swap=(act>0)&(direct>0)&(act!=direct)
                if ((arm.endswith('_act') and newsite.any()) or (arm.endswith('_site') and swap.any())
                        or (arm.endswith('_guard') and (newsite.sum()>8 or swap.sum()>8))):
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
    (stage/'done.json').write_text(json.dumps(cfg))
    stage.rename(out)
    print('published',scene,arm,seed,len(trial.counts),flush=True)


def worker(extra=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.023)
    durations=('2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2')
    queue=[(m,k) for k in SEEDS for m in EXCHANGES] if extra else LABELS
    locks=Path('locks')
    locks.mkdir(exist_ok=True)
    while True:
        pending=0
        progress=False
        for arm,k in queue:
            if arm in ARMS and not Path(f'fit/{arm}_{k}/model.pt').exists():
                exitfile=Path(os.environ['BASE'])/f'log/sgl_fit_{arm}.exit'
                if exitfile.exists():raise RuntimeError(f'unfinished training {arm} {k}')
                pending+=1
                continue
            for s in durations:
                if (Path('maps')/s/f'{arm}_{k}/done.json').exists():continue
                with (locks/f'{s}_{arm}_{k}').open('a') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    run(s,arm,k)
                    progress=True
                    break
            if progress:break
        if not progress:
            if pending==0:break
            time.sleep(5)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--exchange',action='store_true')
    worker(p.parse_args().exchange)
