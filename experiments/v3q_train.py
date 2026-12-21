"""Train six equal-size conditional operators using only the three established training sequences."""
import os,sys
from pathlib import Path
import torch
import numpy as np
from experiments.v3p_train import example,save,order,transfer,tensor_map,stack_rows,file_sha,atomic,SEEDS
from experiments.v3q_protocol import DATA,VP,PUB,TRAIN,read,publish
from splatgain.v3q_learn import Operator,objective,ARMS

STEPS=864


def table(arm):
    batch=[]
    for s in TRAIN:
        rows=read(DATA/f'output/prefix_{s}.csv')
        for r in rows:
            if r['role']!='fit':continue
            i=int(r['index'])
            obs=torch.load(DATA/f'labels/{s}/{i}.pt',map_location='cpu',weights_only=True)
            old=torch.load(VP/f'run/labels/{s}/{i}.pt',map_location='cpu',weights_only=True)
            assert obs['meta']['state']==old['meta']['state']==r['state']
            assert torch.equal(obs['plan'],old['plan']) and torch.equal(obs['keep'],old['keep'])
            assert int(old['visible'][:,:,0].sum())==28 and old['visible'][:,:,0].sum(1).max()<=1
            item=example(old,arm)
            n=1 if arm=='short' else 2
            terms=obs['trials']
            assert [t[0]['mode'] for t in terms]==['none','old','pose','child','both']
            valid=terms[0][3][:n].sum(0)
            zero,oldloss,pose,child,both=[r[1][:n].sum(0) for r in terms]
            y=torch.stack([zero-oldloss,oldloss-pose,oldloss-child,pose+child-oldloss-both],1)
            target=torch.asinh(3.*y/valid.float().clamp_min(1.)[:,None].sqrt())
            plan=obs['keep']
            support=(valid>0)&(plan>=0)
            flags=torch.stack([support,support,support&(plan>=4),support&(plan>=4)],1)
            assert torch.isfinite(target).all()
            item.update(credit=target,credit_mask=flags.float(),credit_idx=torch.arange(102)*6+plan.clamp_min(0))
            batch.append(item)
    assert len(batch)==288
    return batch


def base(arm,k):
    name='mlp' if arm=='mlp' else 'coupled'
    path=VP/f'run/fit/{name}_{k}/model.pt'
    entry,=[r for r in read(PUB.parent/'v3p/models.csv') if r['arm']==name and int(r['seed'])==k]
    assert file_sha(path)==entry['model']
    return path,entry['model']


def train(arm,k,rows):
    out=DATA/f'fit/{arm}_{k}'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'model.pt').exists():
        load(arm,k,'cpu')
        return
    torch.manual_seed(k)
    net=Operator(arm)
    p,sha=base(arm,k)
    init=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    report=net.load_state_dict(init['state'],strict=False)
    assert not report.unexpected_keys and report.missing_keys and all(v.startswith(('transport.','effects.')) for v in report.missing_keys)
    net=net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=1.4e-5,weight_decay=.01,fused=True,capturable=True)
    cfg=dict(seed=k,network=net.cfg,parent=sha,steps=STEPS,params=sum(d.numel() for d in net.parameters()),
             source=file_sha(Path('src/splatgain/v3q_learn.py')),train=file_sha(Path(__file__)))
    logs=[]
    resume=out/'resume.pt'
    if resume.exists():
        old=torch.load(resume,weights_only=True,map_location='cpu')
        prior=old['cfg']
        if prior!=cfg:
            # Before the interrupted run, only the additive ablation allocated a CPU constant in capture.
            assert arm!='additive' and k==11 and len(old['logs'])==576
            assert prior==dict(cfg,source='80a00cff3f57c1eddc5ac50d2b7745a473de24b80b03eb6f206f402eb54073e1',
                train='93453a74a22519997a5d032ef4a0d8c815e0854aebbb947ddc0520c3fc90737b')
            print('accepted compatible non-additive snapshot',arm,k,len(old['logs']),flush=True)
        net.load_state_dict(old['state'])
        opt.load_state_dict(old['opt'])
        logs=old['logs']
    def step():
        opt.zero_grad(set_to_none=True)
        loss,parts=objective(net,**buf)
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return torch.cat([parts,mag[None]])
    start=len(logs)
    graph=None
    for j in range(start,STEPS):
        s,h=order(k,j)
        current=tensor_map(lambda x:x[s*96+h],rows)
        if graph is None:
            buf=tensor_map(torch.clone,current)
            if j<start+4:result=step()
            else:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):result=step()
                graph.replay()
        else:
            transfer(buf,current)
            graph.replay()
        vals=result.tolist()
        if not np.isfinite(vals).all():raise FloatingPointError(vals)
        logs.append(dict(step=j+1,scene=TRAIN[s],sample=h,edit=vals[0],review=vals[1],credit=vals[2],reg=vals[3],norm=vals[4]))
        if (j+1)%96==0 or not j:print(arm,k,j+1,vals,flush=True)
        if j+1 in (288,576):atomic(dict(cfg=cfg,state=net.state_dict(),opt=opt.state_dict(),logs=logs),resume)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    save(out/'steps.csv',logs)
    atomic(dict(cfg=cfg,state=net.state_dict()),out/'model.pt')
    load(arm,k,'cpu')
    if len(read(out/'steps.csv'))==STEPS:resume.unlink(missing_ok=True)


def load(arm,k,device='cuda'):
    item=torch.load(DATA/f'fit/{arm}_{k}/model.pt',weights_only=True,map_location='cpu',mmap=True)
    c=item['cfg']
    assert c['seed']==k and c['steps']==STEPS and c['network']['arm']==arm
    assert c['source']==file_sha(Path('src/splatgain/v3q_learn.py')) and c['train']==file_sha(Path(__file__))
    net=Operator(**c['network'])
    net.load_state_dict(item['state'])
    return net.eval().to(device)


def collect():
    rows=[]
    for k in SEEDS:
        history=None
        for name in ARMS:
            net=load(name,k,'cpu')
            assert all(torch.isfinite(p).all() for p in net.parameters())
            path=DATA/f'fit/{name}_{k}'
            items=read(path/'steps.csv')
            order=[(t['scene'],t['sample']) for t in items]
            assert len(set(order))==288 and len(order)==STEPS
            if history is None:history=order
            assert order==history
            assert not (path/'resume.pt').exists()
            rows.append(dict(arm=name,seed=k,steps=STEPS,params=sum(p.numel() for p in net.parameters()),
                parent=base(name,k)[1],model=file_sha(path/'model.pt'),trace=file_sha(path/'steps.csv')))
    assert len({q['params'] for q in rows})==1
    publish(PUB,'models',rows)
    print(len(rows),rows[0]['params'],len(rows)*STEPS,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    a=sys.argv[1]
    if a=='collect':collect()
    else:
        assert a in ARMS
        torch.cuda.set_per_process_memory_fraction(.065)
        with torch.cuda.stream(torch.cuda.Stream()):
            data=stack_rows(table(a))
            for k in SEEDS:train(a,k,data)
