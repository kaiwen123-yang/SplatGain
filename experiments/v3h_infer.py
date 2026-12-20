"""Dev-only frozen-prefix inference. The score process receives sealed proposals."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import torch
from splatgain.v3h_learn import load, ARMS, MODES


@torch.no_grad()
def infer(checkpoint, packets, arm, seed, destination):
    model, route, tokens=load(checkpoint,'cpu')
    if (model.label,model.seed,tokens)!=(arm,seed,1024) or model.config['width']!=768:
        raise ValueError('unexpected checkpoint')
    outputs={}
    modes=MODES if arm=='joint' else (None,)
    for key, value in packets.items():
        x = value['sensor']
        if sha256(x['ids'].numpy().tobytes()).hexdigest()!=value['identity']:
            raise ValueError('identity changed')
        plans={}
        for mode in modes:
            pred=model(x,tokens,route,interaction=mode)
            tensors={k:getattr(pred,k).detach().contiguous().clone()
                     for k in ('pose','delta','logits','defer')}
            if not all(torch.isfinite(v).all() for v in tensors.values()):
                raise ValueError('nonfinite output')
            plans[arm if mode in (None,'full') else 'joint_'+mode]=tensors
        outputs[key]=dict(identity=value['identity'],prefix=value['prefix'],plans=plans)
    tmp=destination.with_suffix('.tmp')
    torch.save(dict(arm=arm,seed=seed,outputs=outputs,model_sha=sha256(checkpoint.read_bytes()).hexdigest()),tmp)
    tmp.replace(destination)


def run(fit,dev,out):
    torch.set_num_threads(2)
    packets=torch.load(dev,map_location='cpu',weights_only=True)
    if len(packets)!=33 or any(sc not in ('desk','xyz') or k%40!=32 for sc,k in packets):
        raise ValueError('wrong dev set')
    out.mkdir(parents=True,exist_ok=True)
    todo={(arm,seed) for seed in [11,29,47] for arm in ARMS}
    while todo:
        ready=False
        for arm,seed in sorted(todo,key=lambda a:(a[1],a[0])):
            path=fit/f'{arm}_{seed}'/'model.pt'
            if not path.is_file():
                continue
            ready=True
            dest=out/f'{arm}_{seed}.pt'
            if not dest.exists():
                print('start',arm,seed,flush=True)
                infer(path,packets,arm,seed,dest)
            record=torch.load(dest,map_location='cpu',weights_only=True)
            if (set(record['outputs'])!=set(packets) or record['model_sha']!=sha256(path.read_bytes()).hexdigest()
                    or (record['arm'],record['seed'])!=(arm,seed)):
                raise ValueError('wrong receipt')
            todo.remove((arm,seed))
            print('sealed',arm,seed,len(todo),'remaining',flush=True)
        if not ready:
            time.sleep(5)
    (out/'done').write_text('18 models, 33 windows each\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','dev','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
