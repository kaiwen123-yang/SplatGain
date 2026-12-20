"""Supplement with same-ray competition. Preserve the original training order and architecture."""
from pathlib import Path
from argparse import ArgumentParser
import torch
import numpy as np
from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic,order,stack_rows,tensor_map,transfer
from experiments.v3e_paired import save
from experiments.s9_report import read
from splatgain.v3_learn_data import TRAIN
from splatgain.v3o_learn import Policy as Base,objective,K
ARMS=('dense','densemlp')


class Policy(Base):
    def __init__(self,arm='dense',width=768,heads=12,depth=6):
        if arm not in ARMS:raise ValueError(arm)
        super().__init__('mlp' if arm=='densemlp' else 'surface',width,heads,depth)
        self.cfg['arm']=arm


from experiments.v3m_labels import losses

SEEDS=(11,29,47)
STEPS=864


def table(arm):
    batch=[]
    for s in TRAIN:
        rows=read(Path('cache')/s/'checked.csv')
        for r in rows:
            i=int(r['index'])
            item=torch.load(Path('labels')/s/f'{i}.pt',weights_only=True,map_location='cpu')
            assert item['track']==r['track_sha'] and item['scene']==s and item['index']==i
            assert min(item['clock'])>i and len(item['ids'].unique())==204
            f=item['features']
            y=torch.zeros(102,K,2)
            early=torch.zeros_like(y)
            late=torch.zeros_like(y)
            mask=torch.zeros(102,K,dtype=torch.bool)
            available=torch.zeros_like(mask)
            alternate=torch.load(Path('dense')/s/f'{i}.pt',weights_only=True,map_location='cpu')
            override={(j,a):d['dense_mixed'] for j,a,d,*_ in alternate}
            assert len(override)==(6 if len(item['h'])>2 else 0)
            for j,a,fx,base,w0,w1 in item['probes']:
                if override:fx=torch.cat([fx[:2],override[j,a]],0)
                assert f['valid'][j,a] and not mask[j,a] and f['weight'][j]>=1
                z=losses(base if arm=='passive' else fx)
                early[j,a]=z[:2].mean(0)
                if len(z)>=3:
                    late[j,a]=torch.log1p(2.*z[2:].mean(0))
                    available[j,a]=True
                y[j,a]=torch.log1p(2.*(z[:1] if arm=='early' else z).mean(0))
                mask[j,a]=True
            assert mask.sum()==6 and mask.any(1).sum()==3 and torch.isfinite(y).all()
            batch.append(dict(f=f,target=y,mask=mask,first=early,late=late,available=available))
    assert len(batch)==288
    return batch


def train(arm,seed,rows):
    path=Path('fit')/f'{arm}_{seed}'
    path.mkdir(parents=True,exist_ok=True)
    final=path/'model.pt'
    if final.exists():
        check=load(arm,seed,'cpu')
        return
    torch.manual_seed(seed)
    net=Policy(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=4.e-5,weight_decay=.01,capturable=True,fused=True)
    cfg=dict(seed=seed,network=net.cfg,params=sum(v.numel() for v in net.parameters()),
             steps=STEPS,source=file_sha(Path('src/splatgain/v3o_learn.py')),trainer=file_sha(Path(__file__)))
    resume=path/'resume.pt'
    log=[]
    if resume.exists():
        saved=torch.load(resume,weights_only=True,map_location='cpu')
        if saved['cfg']!=cfg:raise ValueError('changed resume')
        log=saved['log']
        net.load_state_dict(saved['state'])
        opt.load_state_dict(saved['opt'])
    start=len(log)
    graph=None
    def step():
        opt.zero_grad(set_to_none=True)
        loss,part=objective(net,**buffer)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return torch.cat([part,norm[None]])
    for i in range(start,STEPS):
        s,j=order(seed,i)
        item=tensor_map(lambda t:t[s*96+j],rows)
        if graph is None:
            buffer=tensor_map(torch.clone,item)
            if i<start+4:
                value=step()
            else:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    value=step()
                graph.replay()
        else:
            transfer(buffer,item)
            graph.replay()
        vals=value.tolist()
        if not np.isfinite(vals).all():raise FloatingPointError(vals)
        log.append(dict(step=i+1,scene=TRAIN[s],sample=j,edit=vals[0],review=vals[1],regularizer=vals[2],norm=vals[3]))
        if (i+1)%96==0 or i==0:print(arm,seed,i+1,vals,flush=True)
        if i+1 in [288,576]:
            atomic(dict(cfg=cfg,state=net.state_dict(),opt=opt.state_dict(),log=log),resume)
    if not all(torch.isfinite(p).all() for p in net.parameters()):raise ValueError('bad weights')
    save(path/'steps.csv',log)
    atomic(dict(cfg=cfg,state=net.state_dict(),peak=int(torch.cuda.max_memory_reserved()/2**20)),final)


def load(arm,seed,device):
    chk=torch.load(Path('fit')/f'{arm}_{seed}/model.pt',map_location='cpu',weights_only=True,mmap=True)
    cfg=chk['cfg']
    if (cfg['steps']!=STEPS or cfg['seed']!=seed or cfg['network']['arm']!=arm
            or cfg['source']!=file_sha(Path('src/splatgain/v3o_learn.py'))
            or cfg['trainer']!=file_sha(Path(__file__))):
        raise ValueError('unregistered weights')
    net=Policy(**cfg['network'])
    net.load_state_dict(chk['state'])
    return net.eval().to(device)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=ARMS)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows=stack_rows(table(a.arm))
        for seed in SEEDS:
            train(a.arm,seed,rows)
            load(a.arm,seed,'cpu')
            d=Path('fit')/f'{a.arm}_{seed}'
            if (d/'model.pt').is_file() and len(read(d/'steps.csv'))==STEPS:
                (d/'resume.pt').unlink(missing_ok=True)
