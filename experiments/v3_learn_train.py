"""Train on physically separated RGB-D rooms with replay and restartable steps.

Use "teach" once to cache a same-observation Adam trajectory. No future
observation enters the optimizer, camera solve, token encoder or state.
Use "fit" to train an arm. All weights and packets are private artifacts.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.s8_joint import setup
from splatgain.v3.tum import role
from splatgain.v3_learn import Operator
from splatgain.v3_learn_data import TRAIN, guard, move, select, subset
from splatgain.v3_learn_fit import adam, corrupted, unroll


def files(args,scene):
    guard(scene,True)
    paths = sorted((args.cache/scene).glob('*.pt'))
    if len(paths)<args.samples:
        raise ValueError(f'{scene} only {len(paths)} packets, need {args.samples}')
    indices = np.linspace(0,len(paths)-1,args.samples).round().astype(int)
    return [paths[i] for i in indices]


def checked(path):
    data = torch.load(path,map_location='cpu',weights_only=True)
    scene = data['scene']
    guard(scene,True)
    a,b,c = data['indices']
    if (path.parent.name!=scene or path.stem!=f'{b:06d}' or not (a<b<c)
            or any(i%8 or role(i,40)!='sensor' for i in (a,b,c))):
        raise ValueError('packet split or identity violation')
    x = data['sensor']
    if set(x) != {'p','cur','old','ids','meta'}:
        raise ValueError('unexpected sensor fields')
    for view in (x['old'],x['cur'],data['supervision']):
        if set(view)!={'T','lens','uv','obs','inside','normal','pre','post'}:
            raise ValueError('unexpected sensor view')
    return data


def clone_input(src):
    # CUDA graph inputs must not alias a cached camera or a teacher tensor.
    return {k:clone_input(v) if isinstance(v,dict) else v.clone() for k,v in src.items()}


def copy_input(dst,src):
    for k,v in dst.items():
        if isinstance(v,dict):
            copy_input(v,src[k])
        else:
            v.copy_(src[k],non_blocking=True)


def atomic(obj,path):
    tmp = path.with_suffix('.pending')
    torch.save(obj,tmp)
    tmp.replace(path)


def teacher_path(args,path):
    label = 'cur' if args.route=='no_history' else 'both'
    return args.cache/f'adam{args.adam_steps}_{label}'/path.parent.name/path.name


def teach(args):
    # Full projected packets permit different budgets to share identical teacher values.
    graph = None
    for scene in args.scenes:
        for j,path in enumerate(files(args,scene)):
            out = teacher_path(args,path)
            if out.exists():
                continue
            out.parent.mkdir(parents=True,exist_ok=True)
            data = checked(path)
            if graph is None:
                x = move(data['sensor'],'cuda')
                for _ in range(2):
                    adam(x,args.adam_steps,args.route)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    result = adam(x,args.adam_steps,args.route)
            else:
                copy_input(x,data['sensor'])
            graph.replay()
            teacher = move(result,'cpu')
            if not all(torch.isfinite(v).all() for v in teacher.values()):
                raise FloatingPointError('invalid teacher')
            atomic(dict(adam=teacher,source=data['source'],indices=data['indices']),out)
            if j%16==0:
                print('teacher',scene,j,flush=True)


def load(args):
    bank,manifest = [],{}
    for scene in args.scenes:
        tensors,indices = [],[]
        for path in files(args,scene):
            item = checked(path)
            ref = torch.load(teacher_path(args,path),map_location='cpu',weights_only=True)
            if ref['source']!=item['source'] or ref['indices']!=item['indices']:
                raise ValueError('stale teacher')
            if args.route=='no_future':
                item['supervision'] = item['sensor']['cur']
            tensors.append(move(dict(x=item['sensor'],y=item['supervision'],ref=ref['adam']),'cuda'))
            indices.append(item['indices'][1])
        manifest[scene] = indices
        bank.append(tensors)
    return bank,manifest


def log_record(j,values,norm):
    names = ('loss','choice','teacher','expected','delayed','gate','agreement',
             'pose_norm','joint')
    row = dict(step=j,grad_norm=float(norm))
    row.update(zip(names,values.tolist()))
    if not np.isfinite(list(row.values())).all():
        raise FloatingPointError(f'nonfinite gradient or objective at {j}')
    return row


def train(args):
    args.folder.mkdir(parents=True,exist_ok=True)
    final = args.folder/'model.pt'
    if final.exists():
        raise FileExistsError('completed run already exists')
    torch.manual_seed(args.seed)
    bank,manifest = load(args)
    net = Operator(args.kind,args.width,args.depth,args.width//64).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01,
                                  capturable=True,fused=True)
    info = dict(network=net.config,seed=args.seed,scenes=list(args.scenes),manifest=manifest,
                adam_steps=args.adam_steps,tokens=args.tokens,unroll=args.unroll,route=args.route,
                lr=args.lr,steps=args.steps)
    logs = []
    checkpoint = args.folder/'resume.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['config']!=info:
            raise ValueError('incompatible resume settings')
        net.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        logs = saved['logs']
        del saved
    start = perf_counter()
    graph = None
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss,stats,_ = unroll(net,x,y,teacher,args.tokens,args.route,args.unroll)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        return stats,norm
    resumed = len(logs)
    for j in range(resumed,args.steps):
        # Step-indexed replay makes restarts independent of batch-loader/RNG history.
        rng = np.random.default_rng([args.seed,j])
        scene = j%len(bank)
        item = bank[scene][int(rng.integers(args.samples))]
        ids = select(len(item['x']['p']),args.tokens,float(rng.random())).cuda()
        sample = subset(item,ids)
        mode = ('clean','clean','mid','wrong')[int(rng.integers(4))]
        state,target = corrupted(sample['x'],sample['ref'],mode)
        if graph is None:
            x,y,teacher = clone_input(state),clone_input(sample['y']),target.clone()
            if j<resumed+3:
                stats,norm = step()
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    stats,norm = step()
                graph.replay()
        else:
            copy_input(x,state)
            copy_input(y,sample['y'])
            teacher.copy_(target)
            graph.replay()
        row = log_record(j+1,stats,norm)
        row.update(scene=args.scenes[scene],state=mode)
        logs.append(row)
        if j+1 in args.milestones and j+1<args.steps:
            # Preserve a matched-step comparison before additional optimization.
            recorded = dict(info,steps=j+1,planned_steps=args.steps,milestone=True)
            atomic(dict(**recorded,model=net.state_dict(),complete=True),
                   args.folder/f'model_{j+1}.pt')
        if (j+1)%args.save_every==0 or j+1==args.steps:
            print(args.kind,args.route,args.seed,j+1,round(row['loss'],5),
                  round(row['agreement'],4),flush=True)
            atomic(dict(config=info,model=net.state_dict(),optimizer=optimizer.state_dict(),
                        logs=logs),checkpoint)
    table = args.folder/'steps.csv'
    with table.with_suffix('.pending').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(logs[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(logs)
    table.with_suffix('.pending').replace(table)
    atomic(dict(**info,model=net.state_dict(),complete=True),final)
    print('complete',sum(p.numel() for p in net.parameters()),
          torch.cuda.max_memory_allocated(),round(perf_counter()-start,3),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('fit','teach'))
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',choices=TRAIN,required=True)
    p.add_argument('--folder',type=Path)
    p.add_argument('--kind',choices=('mlp','plain','geo','off'),default='geo')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--width',type=int,default=384)
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--adam-steps',type=int,default=8)
    p.add_argument('--route',choices=('full','no_history','no_camera','no_competition',
                                    'no_solve','no_future','wrong_visibility'),default='full')
    p.add_argument('--steps',type=int,default=512)
    p.add_argument('--save-every',type=int,default=128)
    p.add_argument('--milestones',type=int,nargs='*',default=(384,))
    p.add_argument('--unroll',type=int,default=2)
    p.add_argument('--lr',type=float,default=8e-5)
    args = p.parse_args()
    if args.mode=='fit' and not args.folder:
        p.error('--folder required for training')
    if len(set(args.scenes))!=len(args.scenes) or args.width%64 or min(
            args.samples,args.steps,args.save_every,args.adam_steps)<1:
        p.error('invalid dimensions or duplicated scenes')
    setup()
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(.9,41*(2**30)/gpu.total_memory))
    with torch.cuda.stream(torch.cuda.Stream()):
        (teach if args.mode=='teach' else train)(args)
