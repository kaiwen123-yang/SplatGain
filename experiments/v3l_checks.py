"""Post-fit budget, isolation and relation checks. Run in the private training directory."""
from pathlib import Path
import torch
import numpy as np
from experiments.v3l_train import SEEDS,ARMS,TRAIN,table,load,STEPS
from experiments.v3h_stream_report import read,publish
from experiments.v3h_learn_report import file_sha
from splatgain.v3k_learn import combine


@torch.inference_mode()
def check():
    rows=[]
    batch=table('trace')
    packets=[{k:v.cuda() for k,v in q['f'].items()} for q in batch[::12]]
    for arm in ARMS:
        for s in SEEDS:
            d=Path('fit')/f'{arm}_{s}'
            log=read(d/'steps.csv')
            keys=[(r['scene'],int(r['sample'])) for r in log]
            if (len(log)!=STEPS or set(keys)!={(n,i) for n in TRAIN for i in range(96)}
                    or not np.isfinite([[float(r[k]) for k in ('select','action','marginal','norm')] for r in log]).all()):
                raise ValueError('invalid trace')
            net=load(arm,s,'cuda')
            n=sum(t.numel() for t in net.parameters())
            def actions(q):
                y,z=net(q)
                ph=torch.zeros(len(y),4,1,device=y.device)
                return combine(q,ph,(y,z),'both')['act']
            changed=0
            for q in packets:
                original=actions(q)
                altered=actions(dict(q,edges=torch.zeros_like(q['edges'])))
                if (original>0).sum()!=64:raise ValueError('budget')
                changed+=int((original!=altered).sum())
            if (arm=='noedge')!=(changed==0):raise ValueError('unexpected relation use')
            rows.append(dict(arm=arm,seed=s,params=n,steps=len(log),windows=len(packets),changes_zero_edges=changed,
                             model=file_sha(d/'model.pt'),trace=file_sha(d/'steps.csv')))
            print(arm,s,n,changed,flush=True)
    if len(set(t['params'] for t in rows))!=1:raise ValueError('capacity mismatch')
    publish(Path(__file__).resolve().parents[1]/'results/v3l','models',rows)


if __name__=='__main__':check()
