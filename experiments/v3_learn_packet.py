"""Build sensor-only windows, or profile one real CUDA training update per shape."""
import argparse
from copy import copy
import csv
import gc
from pathlib import Path
from time import perf_counter

import torch

from experiments.s8_joint import setup
from splatgain.seedmap import SeedMap
from splatgain.v3_learn import Operator
from splatgain.v3_learn_data import (TRAIN, build, move, packet, select,
                                     sensor_stream, subset, write)
from splatgain.v3_learn_fit import adam, unroll


def fit_one(net,opt,x,later,teacher,tokens):
    opt.zero_grad(set_to_none=True)
    loss,_,out = unroll(net,x,later,teacher,tokens,'full',1)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.item(),norm.item(),out


def proposed(result):
    counts = torch.bincount(result.logits.detach().argmax(1),minlength=4).cpu()
    return dict(raw_keep=int(counts[0]), raw_edit=int(counts[1]), raw_drop=int(counts[2]),
                raw_split=int(counts[3]), raw_delta_rms=float(result.delta.detach().square().mean().sqrt()))


def check(path,trial,x,later,tokens,depth,width,teacher):
    torch.manual_seed(11)
    cfg = dict(kind='geo',width=width,heads=width//64,depth=depth)
    net = Operator(**cfg).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-4,fused=True)
    params = sum(p.numel() for p in net.parameters())
    torch.cuda.synchronize()
    start = perf_counter()
    loss,norm,result = fit_one(net,opt,x,later,teacher,tokens)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    peak = torch.cuda.max_memory_allocated()
    # Check that the actual edited state remains serializable after topology changes.
    model,_,stats = write(trial,x,result)
    spec = dict(params=params,wall_ms=1000*elapsed,peak_bytes=peak,loss=loss,
                grad_norm=norm,changed=int(model.fingerprint!=trial.fingerprint),
                input_sha=trial.fingerprint,pre_sha=model.fingerprint,**stats,**proposed(result))
    # A randomly initialized network may legally choose no intervention.
    # Keep the refusal, then test the already-scheduled gradient step on
    # exactly the same packet and same seed. Never force an action.
    with torch.no_grad():
        updated = net(x,tokens)
        after,_,post = write(trial,x,updated)
    spec.update({'post_'+k:v for k,v in proposed(updated).items()})
    spec.update(post_changed=int(after.fingerprint!=trial.fingerprint),post_sha=after.fingerprint,
                post_keep=post['keep'],post_edited=post['edited'],
                post_drop=post['drop'],post_split=post['split'])
    if tokens==1024:
        # Match the entire following optimizer step, not just loaded weights.
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict()),path)
        expected,_,_ = fit_one(net,opt,x,later,teacher,tokens)
        stored = torch.load(path,weights_only=True,map_location='cpu')
        net.load_state_dict(stored['model'])
        opt.load_state_dict(stored['optimizer'])
        actual,_,_ = fit_one(net,opt,x,later,teacher,tokens)
        path.unlink()
        spec['resume_loss_abs'] = abs(actual-expected)
        if abs(actual-expected)>1e-5:
            raise RuntimeError('checkpoint mismatch')
    return spec


def capacity(args):
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(.9,42*(2**30)/gpu.total_memory))
    seq = sensor_stream(args.root,args.scene,args.track,train=True)
    accepted = (v for _,v in seq if v is not None)
    old,cur,later = next(accepted),next(accepted),next(accepted)
    before = SeedMap(max_additions=3072)
    before.update(old)
    trial = copy(before)
    trial.update(cur)
    full,y = packet(before,trial,cur,old,future=later)
    cols = ('scene','index','width','depth','tokens','sites','params','wall_ms','peak_bytes',
            'loss','grad_norm','changed','keep','edited','drop','split','rejected_birth',
            'input_sha','pre_sha','post_sha','raw_keep','raw_edit','raw_drop','raw_split','raw_delta_rms',
            'post_raw_keep','post_raw_edit','post_raw_drop','post_raw_split','post_raw_delta_rms',
            'resume_loss_abs','post_changed','post_keep','post_edited','post_drop','post_split','status')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x',newline='') as dst:
        writer = csv.DictWriter(dst,cols,lineterminator='\n')
        writer.writeheader()
        for depth in args.depth:
            for tokens in args.tokens:
                ids = select(len(full['p']),tokens,.5)
                x = move(subset(full,ids),'cuda')
                later = move(subset(y,ids),'cuda')
                teacher = adam(x,8)['x']
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                row = dict(scene=args.scene,index=cur.uid,width=args.width,depth=depth,
                           tokens=tokens,sites=len(ids))
                try:
                    result = check(args.output.with_suffix('.restore'),trial,x,later,tokens,
                                   depth,args.width,teacher)
                    row.update(result,status='ok' if result['changed'] else
                               'kept_initial' if result['post_changed'] else 'no_edit')
                except torch.cuda.OutOfMemoryError:
                    row.update(status='oom')
                writer.writerow(row)
                dst.flush()
                print(row,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('build','capacity'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scene',choices=TRAIN,required=True)
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--width',type=int,default=768)
    p.add_argument('--depth',type=int,nargs='+',default=(6,12,24))
    p.add_argument('--tokens',type=int,nargs='+',default=(1024,2048,4096,8192))
    args = p.parse_args()
    setup()
    if args.mode=='build':
        build(args.root,args.scene,args.track,args.output,args.limit)
    else:
        capacity(args)
