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
from splatgain.v3k_learn import Policy,labels,objective,ARMS

SEEDS=(11,29,47)
STEPS=864


def table(arm):
    batch=[]
    reports=[]
    for scene in TRAIN:
        parts=[]
        rows=read(Path('cache')/scene/'checked.csv')
        if len(rows)!=96:raise ValueError('incomplete scene')
        for r in rows:
            i=int(r['index'])
            x=torch.load(Path('forks')/scene/f'{i}.pt',map_location='cpu',weights_only=True)
            next_ids=x['future']
            if (x['scene']!=scene or x['index']!=i or x['source']!=r['track_sha'] or x['uid']!=r['ids_sha']
                    or not next_ids or next_ids!=sorted(set(next_ids)) or min(next_ids)<=i
                    or any(k%8 for k in next_ids) or not (x['choices'].ge(0).sum(1)==64).all()
                    or not torch.isfinite(x['cost']).all() or x['horizons']!=[j for j in [1,2,4,8] if j<=len(next_ids)]):
                raise ValueError('invalid fork')
            values,mask=labels(x,arm)
            batch.append(dict(f=x['features'],y=values,valid=mask))
            parts.append([len(next_ids),len(x['horizons']),int(mask.any(1).sum()),int(x['changed'])])
        d=np.asarray(parts)
        reports.append(dict(scene=scene,prefixes=len(parts),branches=4*len(parts),edits=4*len(parts)*64,
                        future_8=int((d[:,0]==8).sum()),sensor_updates=int(5*(d[:,0]-1).sum()),
                        score_passes=int(5*d[:,1].sum()),sites=int(d[:,2].sum()),different_reassociations=int(d[:,3].sum())))
    return batch,reports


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
             steps=STEPS,source=file_sha(Path('src/splatgain/v3k_learn.py')),trainer=file_sha(Path(__file__)))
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
        log.append(dict(step=i+1,scene=TRAIN[s],sample=j,select=vals[0],action=vals[1],norm=vals[2]))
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
            or cfg['source']!=file_sha(Path('src/splatgain/v3k_learn.py'))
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
        batch,reports=table(a.arm)
        if not Path(f'output/forks_{a.arm}.csv').exists():
            save(Path(f'output/forks_{a.arm}.csv'),reports)
        rows=stack_rows(batch)
        for seed in SEEDS:train(a.arm,seed,rows)
