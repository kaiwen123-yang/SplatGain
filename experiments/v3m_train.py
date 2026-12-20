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
from splatgain.v3m_learn import Policy,objective,ARMS
from experiments.v3m_labels import losses
from experiments.v3i_learn_train import revise
from experiments.v3l_credit import records

SEEDS=(11,29,47)
STEPS=864


def table(arm):
    rows=[]
    for scene in TRAIN:
        for r in read(Path('cache')/scene/'checked.csv'):
            i=int(r['index'])
            def item(folder):
                return torch.load(Path(folder)/scene/f'{i}.pt',weights_only=True,map_location='cpu')
            record,fork=item('labels'),item('forks')
            if (record['track']!=r['track_sha'] or record['uid']!=r['ids_sha'] or
                record['future']!=fork['future'] or min(record['future'])<=i or
                record['idx']!=i or record['scene']!=scene):raise ValueError('different history')
            prior,pmask=labels(fork,'one' if arm=='short' else 'split')
            f=record['features']
            for k,t in fork['features'].items():
                if not torch.allclose(f[k],t,atol=1e-4,rtol=1e-4):raise ValueError(('changed features',scene,i,k))
            mask=torch.zeros_like(f['valid'])
            y=torch.zeros(204,4,2)
            for j,u,a,fx in record['probes']:
                if u!=record['ids'][j] or mask[j,a] or not f['valid'][j,a]:raise ValueError('invalid action')
                gain=losses(fx[:1] if arm=='short' else fx)
                y[j,a]=gain.mean(0)
                mask[j,a]=True
            if not torch.equal(mask[record['sites']],f['valid'][record['sites']]) or int(mask.any(1).sum())!=6:
                raise ValueError('incomplete probes')
            rows.append(dict(f=f,labels=y,mask=mask,prior=prior,prior_mask=pmask))
    if len(rows)!=288:raise ValueError('wrong number of samples')
    return rows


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
             steps=STEPS,source=file_sha(Path('src/splatgain/v3m_learn.py')),trainer=file_sha(Path(__file__)))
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
        log.append(dict(step=i+1,scene=TRAIN[s],sample=j,select=vals[0],action=vals[1],channels=vals[2],norm=vals[3]))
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
            or cfg['source']!=file_sha(Path('src/splatgain/v3m_learn.py'))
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
