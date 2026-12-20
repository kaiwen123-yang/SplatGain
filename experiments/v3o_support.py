"""Training-only review stress test. Fix targets, vary visibility of an unexecuted alternative."""
import os,sys
from pathlib import Path
import torch,numpy as np
from experiments.v3o_train import load,table,SEEDS
from experiments.v3h_stream_report import read,publish
from splatgain.v3_learn_data import TRAIN

OUT=Path(os.environ['DATA'])/'output'


@torch.inference_mode()
def run(arm,k):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.025)
    net=load(arm,k,'cuda')
    samples=table(arm)
    decisions=[]
    for s in TRAIN:
        for r in read(Path('cache')/s/'checked.csv'):
            file=Path('labels')/s/(r['index']+'.pt')
            item=torch.load(file,weights_only=True,map_location='cpu')
            decisions.append((s,torch.as_tensor(item['plan'])))
    assert len(samples)==len(decisions)==288
    out=[]
    for item,(s,plan) in zip(samples,decisions,strict=True):
        f={k:v.cuda() for k,v in item['f'].items()}
        mask=item['mask'].cuda()
        late=item['late'].cuda()
        ok=item['available'].cuda()
        obs=item['first'].cuda()
        direct=mask&(torch.arange(mask.shape[1],device='cuda')[None,:]==plan.cuda()[:,None])
        alt=mask&~direct
        assert direct.sum()==alt.sum()==3 and torch.equal(direct.any(1),alt.any(1))
        def predict(m):
            v,cp=net(f,torch.where(m[:,:,None],obs,0.),m)
            return cp[:,:,0]-cp[:,:,1]
        ref=predict(mask)
        first=predict(direct)
        other=predict(alt)
        blank=predict(torch.zeros_like(mask))
        target=late[:,:,0]-late[:,:,1]
        for name,selector,picked in [('direct',direct,first),('alternative',alt,other)]:
            take=ok&selector
            for tr,a,b,c in torch.stack([target,ref,picked,blank],-1)[take].cpu().numpy():
                out.append((s,name,*map(float,[tr,a,b,c])))
    stats=[]
    for s in TRAIN:
        for branch in ('direct','alternative'):
            y,both,single,blank=np.array([r[2:] for r in out if r[:2]==(s,branch)]).T
            active=abs(y)>.05
            for visibility,value in [('two',both),('one',single),('none',blank)]:
                d=value-both
                stats.append(dict(scene=s,arm=arm,seed=k,observed=branch,evidence=visibility,targets=len(y),
                  active=int(active.sum()),correct=int(((value*y>0)&active).sum()),
                  sign_flips=int(((both*value<0)&active).sum()),absolute_sum=float(abs(value-y).sum()),
                  change_sum=float(abs(d).sum())))
    print(arm,k,len(out),flush=True)
    publish(OUT,f'support_{arm}_{k}',stats)


def collect():
    records=sum([read(OUT/f'support_{a}_{k}.csv') for a in ('surface','mlp') for k in SEEDS],[])
    assert len(records)==108
    for a in ('surface','mlp'):
        for v in ('two','one','none'):
            q=[r for r in records if r['arm']==a and r['evidence']==v]
            def t(key):return sum(float(r[key]) for r in q)
            print(a,v,int(t('targets')),int(t('active')),int(t('correct')),int(t('sign_flips')),
                  round(t('absolute_sum')/t('targets'),6),round(t('change_sum')/t('targets'),6))
    publish(Path(__file__).resolve().parents[1]/'results/v3o','review_support',records)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:
        a,k=sys.argv[1].split('_')
        run(a,int(k))
