"""Six matched queues with true chronological forks, no fr1 inputs."""
from pathlib import Path
from argparse import ArgumentParser
import torch
import numpy as np
from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic,order,stack_rows,tensor_map,transfer
from experiments.v3e_paired import save
from experiments.s9_report import read
from splatgain.v3_learn_data import TRAIN
from splatgain.v3k_learn import labels
from splatgain.v3l_learn import Policy,objective,ARMS,relations
from experiments.v3i_learn_train import revise
from experiments.v3l_credit import records

SEEDS=(11,29,47)
STEPS=864


def table(arm):
    batch=[]
    for salt,scene in enumerate(TRAIN,1):
        archive=torch.load(Path('sources')/(scene+'.pt'),weights_only=True,map_location='cpu')
        for r,fork,x in records(Path('.'),scene):
            i=r['index']
            x,rev=revise(x,archive[i],i,0.,salt)
            feat=fork['features']
            feat['edges']=relations(x,rev)
            y,mask=labels(fork,'one' if arm=='short' else 'split')
            targets=torch.zeros(len(y),4,4)
            weights=torch.zeros_like(targets)
            for branch in r['branches']:
                j,a,b=[branch[k] for k in ('index','current','other')]
                d=branch['delta'][:1] if arm=='short' else branch['delta']
                # Marginal gain on the same unedited projection stencils.
                gain=d[:,1].mean()
                targets[j,a,b]=(.5*gain).asinh()
                weights[j,a,b]=1.+(d[:,4].sum()/(d[:,3].sum()+1.e-6)).clamp(0.,1.)
            batch.append(dict(f=feat,y=y,valid=mask,pairs=targets,weights=weights))
    if len(batch)!=288:raise ValueError('unbalanced split')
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
             steps=STEPS,source=file_sha(Path('src/splatgain/v3l_learn.py')),trainer=file_sha(Path(__file__)))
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
        log.append(dict(step=i+1,scene=TRAIN[s],sample=j,select=vals[0],action=vals[1],marginal=vals[2],norm=vals[3]))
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
            or cfg['source']!=file_sha(Path('src/splatgain/v3l_learn.py'))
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
        for seed in SEEDS:train(a.arm,seed,rows)
