"""Matched training on sensor prefixes only. No supplied alternative observations at review."""
from pathlib import Path
from argparse import ArgumentParser
import torch,numpy as np
from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic,order,stack_rows,tensor_map,transfer
from experiments.v3e_paired import save
from experiments.s9_report import read
from splatgain.v3_learn_data import TRAIN
from splatgain.v3p_learn import Joint,objective,ARMS
from experiments.v3m_labels import losses

SEEDS=(11,29,47)
STEPS=864


def example(item,arm):
    visible=item['visible']
    assert visible.shape==(102,6,3) and (visible[:,:,0].sum(1)<=1).all()
    target=torch.zeros(4,3,2)
    idx=torch.zeros(4,3,dtype=torch.long)
    mask=torch.zeros(4,3)
    observed=torch.zeros(4)
    for i,(_,_,_,tests) in enumerate(item['jobs']):
        for j,(g,a,raw,_) in enumerate(tests):
            assert bool(visible[g,a,0])==(j==0)
            idx[i,j]=g*6+a
            stats=raw[:1] if arm=='short' else raw
            weight=(stats[:,6]>0).float()
            q=(losses(stats)*weight[:,None]).sum(0)/weight.sum().clamp_min(1.)
            target[i,j]=torch.log1p(2.*q)
            mask[i,j]=float(weight.sum()>0 and not (j==2 and arm=='noexchange'))
            if j==0:
                gain,harm=.5*torch.expm1(visible[g,a,1:])
                observed[i]=(gain-harm).asinh()
    return dict(f=item['f'],visible=visible,idx=idx,target=target,mask=mask,observed=observed)


def table(arm):
    batch=[]
    for s in TRAIN:
        rows=read(Path('output')/f'prefix_{s}.csv')
        fit=[r for r in rows if r['role']=='fit']
        assert len(fit)==96
        for r in fit:
            i=int(r['index'])
            item=torch.load(Path('labels')/s/f'{i}.pt',weights_only=True,map_location='cpu')
            assert item['meta']['state']==r['state'] and item['meta']['scene']==s and item['meta']['role']=='fit'
            assert min(item['future'])>i and len(item['future'])==8
            batch.append(example(item,arm))
    return batch


def train(arm,seed,rows):
    path=Path('fit')/f'{arm}_{seed}'
    path.mkdir(parents=True,exist_ok=True)
    final=path/'model.pt'
    if final.exists():
        check=load(arm,seed,'cpu')
        return
    torch.manual_seed(seed)
    net=Joint(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=4.e-5,weight_decay=.01,capturable=True,fused=True)
    cfg=dict(seed=seed,network=net.cfg,params=sum(v.numel() for v in net.parameters()),
             steps=STEPS,source=file_sha(Path('src/splatgain/v3p_learn.py')),trainer=file_sha(Path(__file__)),solver=file_sha(Path('src/splatgain/v3p_solve.py')))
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
            or cfg['source']!=file_sha(Path('src/splatgain/v3p_learn.py'))
            or cfg['solver']!=file_sha(Path('src/splatgain/v3p_solve.py'))
            or cfg['trainer']!=file_sha(Path(__file__))):
        raise ValueError('unregistered weights')
    net=Joint(**cfg['network'])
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
