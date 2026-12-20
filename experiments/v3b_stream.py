"""Sensor-time or unpaced live RGB-D mapping with validated versioned refinements.

Only the optional audit after shutdown opens held views or motion capture.
All online decisions are prefix-causal. Journal records contain sparse edits,
never full map copies. Run each trial in its own process.
"""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from pathlib import Path
import json
from time import perf_counter, process_time
import resource

import cv2
import numpy as np
import torch

from experiments.v3_bench import setup, save, low, arrays
from experiments.v3_map_projection import bounded_field
from splatgain.v3b_input import packets
from splatgain.real.sequence import Frame
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs
from splatgain.v3b_atlas import Atlas
from splatgain.v3b_patch import Patch
from splatgain.v3b_publish import Hub
from splatgain.v3b_track import Frontend


def tick(seq,i):
    # Registration can start only when both synchronized packets have arrived.
    return (max(seq[i][:2])-max(seq[0][:2]))*1000


def loader(a):
    if not a.model:
        return None
    if getattr(a,'v3h',False):
        from splatgain.v3h_learn import load
    elif a.legacy:
        from experiments.v3_learn_eval import load
    else:
        from splatgain.v3b_learn import load
    net,route,tokens=load(a.model,a.device)
    if a.graph:
        from splatgain.v3b_graph import Captured
        net=Captured(net,route,tokens)
    return net,route,tokens


def candidate(a, network, previous, state, view, split_budget):
    from splatgain.v3_learn_data import packet, move, write
    from splatgain.v3b_map_guard import review
    model, route, tokens = network
    history = [obs.frame for obs in state.history[:-1]]
    if a.active:
        from splatgain.v3b_active import recent_packet
        x,context_rows = recent_packet(previous,state,view,(tokens-1)//5,a.active)
    else:
        x = packet(previous.model,state.model,view,history[-1],sites=(tokens-1)//5)
        context_rows = len(state.uid)
    x = move(x,a.device)
    with torch.no_grad():
        pred = model(x,tokens,route)
        edited, gather, stats = write(state.model,x,pred,max_splits=split_budget,compact=a.compact)
        rows = x['ids'].cpu().numpy()
        if a.guard:
            edited,gather,witness = review(state.model,edited,gather,history[-7:-1],touched=rows)
            stats.update({'witness_'+k:v for k,v in witness.items()})
        if not a.legacy:
            stats.update(deferred=int(pred.defer.sum()), camera_gain=float(pred.camera_gain))
        stats.update(pose_mm=float(pred.pose[:3].norm())*1000,sites=len(rows),context_rows=context_rows)
        applied = stats.get('witness_accepted',stats['edited']+stats['drop']+stats['split'])
        patch = Patch.capture(state,edited,gather,rows) if applied else None
        result = state.apply(edited,gather,compact=a.compact) if applied else state
        if a.delay:
            from splatgain.v3b_learn import DelayBuffer
            buffer = DelayBuffer(max_splits=a.splits)
            stats['pending'] = buffer.record(state.uid,result.uid,x,pred,gather,state.epoch)
            result=replace(result,pending=buffer)
        return result, dict(**stats,patch=patch,applied=applied)


def renderer(a):
    if a.renderer == 'covariance':
        from splatgain.v3b_device import render_covariance
        return render_covariance
    if a.renderer == 'gsplat':
        from splatgain.v3_map import Keyframes, render, parameters
        @torch.no_grad()
        def draw(model, view):
            p = parameters(model)
            c = Keyframes.from_frames([view])
            img,z,opacity = render(p,c)
            # RGB, accumulated depth and alpha. Final audit uses first-hit depth separately.
            return torch.cat((img[0],z[0,...,None],opacity[0,...,None]),-1).cpu().numpy()
    else:
        engine = Tiled(a.device)
        def draw(model, view):
            field = bounded_field(arrays(model),view.K,view.pose,view.size)
            return engine(field,view.K,view.pose,view.size)[0]
    return draw


def emit(out, hub, rows, writes, patches):
    save(out/'track.csv',rows)
    save(out/'writes.csv',writes)
    sparse = {}
    for r in hub.events:
        patch = r.pop('patch',None)
        if patch is not None and r['status']=='accepted':
            patches[(r['index'],'post')]=patch
    for (i,when), item in patches.items():
        for k,v in vars(item).items():
            sparse[f'{i}_{when}_{k}']=v
    np.savez(out/'patches.npz',**sparse)
    if hub.events:
        save(out/'events.csv',hub.events)
    (out/'epochs.json').write_text(json.dumps(hub.epochs)+'\n')


def run(a):
    setup()
    cv2.setRNGSeed(0)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    root = a.tum/('rgbd_dataset_freiburg'+a.scene)
    seq, _ = pairs(root)
    init = perf_counter()
    net = loader(a)
    draw = renderer(a) if a.render else None
    if a.front=='fast':
        from splatgain.v3b_track_fast import FastFrontend
        tracker=FastFrontend(horizon=a.window)
    else:
        tracker = Frontend(mode=a.front,horizon=a.window)
    if a.device=='cuda':
        if a.pipeline and draw:
            # Charge cold start separately; no sensor or query enters the warmup.
            synthetic=Frame('0',0.,np.array([[50.,0.,8.],[0.,50.,8.],[0.,0.,1.]]),
                            np.eye(4),np.zeros((16,16,3),np.float32),np.ones((16,16),np.float32))
            warm,_=Atlas.empty().integrate(0,synthetic)
            draw(warm.model,synthetic)
            del warm,synthetic
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    init_ms = 1000*(perf_counter()-init)
    steps, trace, patches = [], [], {}
    cpu = process_time()
    hub = Hub(Atlas.empty(a.window))
    try:
        release = lambda i: tick(seq,i) if a.paced else None
        for i,frame,due,stamp,decoded in packets(root,seq,a.stride,hub.now,release,a.pipeline):
            t,d,_=seq[i]
            if i%a.stride:
                trace.append(dict(index=i,rgb_time=t,depth_time=d,status='decimated',T_wc='',
                                  due_ms=due,backlog_ms=stamp-due,tracking_ms=0.))
                continue
            taken=hub.now()
            key = i%8==0
            ticket,previous = hub.snapshot(freeze=key)
            if key and a.feedback and previous.key>=0:
                tracker.attach_map(previous.model)
            T,changes,info = tracker.push(i,frame)
            valid = T is not None
            trace.append(dict(index=i,rgb_time=t,depth_time=d,status=info['status'],
                T_wc=json.dumps(T.tolist(),separators=(',',':')) if valid else '',
                due_ms=due,backlog_ms=taken-due,tracking_ms=hub.now()-stamp,
                decode_ms=decoded-stamp,ready_wait_ms=taken-decoded,
                prior_key=ticket.key,prior_epoch=ticket.epoch,prior_edit=ticket.edit,
                **{k:info.get(k,'') for k in ('map_attached','map_rays','map_accepted','recovery','loop','ba')}))
            if not key:
                continue
            row=dict(index=i,integrated=int(valid),revisions='{}')
            steps.append(row)
            if not valid:
                hub.unfreeze()
                continue
            full=Frame(frame.uid,t,frame.K,T,frame.rgb,frame.depth)
            view=low(full,T)
            start=hub.now()
            state,stats=previous.revise(changes,a.anchors)
            row.update(**stats,revision_ms=hub.now()-start)
            row['revisions']=json.dumps({k:v.tolist() for k,v in changes.items()},separators=(',',':'))
            split_budget=a.splits
            if state.pending is not None:
                buffer=copy(state.pending)
                state=replace(state,pending=None)
                ids=buffer.items['uid'] if buffer.items else []
                # Exclude the prediction view and the one used as its history token.
                witnesses=[r.frame for r in state.history[:-2][-6:]] if a.guard_delay else None
                model,gather,info=buffer.review(state.model,state.uid,view,state.epoch,witnesses=witnesses)
                row.update({'delayed_'+k:v for k,v in info.items()})
                split_budget-=info['accepted_splits']
                if model is not state.model:
                    patches[i,'pre']=Patch.capture(state,model,gather,np.searchsorted(state.uid,ids))
                    state=state.apply(model,gather,compact=a.compact)
            state_before=state
            state, report=state.integrate(i,view)
            tag=hub.publish(state)
            row.update(points=len(state.uid),epoch=state.epoch,edits=state.edits,added=report['added'],
                       base_ms=hub.now()-due,history=len(state.history))
            def consumer(m,f=full):
                img=draw(m,f)
                if not np.isfinite(img).all():
                    raise ValueError('nonfinite host image')
                return img,dict(channels=img.shape[-1],render_points=len(m.counts))
            if draw:
                hub.request(due,consumer,tag)
            if net and len(state.history)>=2 and (not a.skip_stale or hub.now()<due+a.budget):
                def solve(before=state_before,current=state,v=view,budget=split_budget):
                    return candidate(a,net,before,current,v,budget)
                hub.propose(tag,due,due+a.budget if a.paced else float('inf'),solve,
                            consumer if draw else None,sync=a.sync)
            elif net and len(state.history)>=2:
                hub.events.append(dict(kind='edit',index=i,epoch=tag.epoch,edit=0,
                                       due=due,status='late_before_dispatch'))
            if i%320==0:
                print(a.scene,i,state.epoch,report['points'],round(hub.now()),flush=True)
        hub.finish()
    except BaseException:
        try:
            hub.finish()
        finally:
            emit(out,hub,trace,steps,patches)
        raise
    wall=hub.now()
    cpu_s=process_time()-cpu
    emit(out,hub,trace,steps,patches)
    result=hub.main
    audit=result.audit()
    result.model.save(out/'map.npz')
    np.savez(out/'ids.npz', uid=result.uid,owner=result.owner,parent=result.parent,seen=result.seen)
    totals=dict(scene=a.scene,front=a.front,anchors=a.anchors,feedback=int(a.feedback),
        model=a.model.parent.name if a.model else 'seed', legacy=int(a.legacy),guard=int(a.guard),
        delay=int(a.delay),sync=int(a.sync),paced=int(a.paced),budget=a.budget,renderer=a.renderer if a.render else 'none',
        stride=a.stride,skip_stale=int(a.skip_stale),window=a.window,pipeline=int(a.pipeline),
        active_keys=a.active,graph=int(a.graph),compact=int(a.compact),
        guard_delay=int(a.guard_delay),
        attempts=len(trace),poses=sum(bool(r['T_wc']) for r in trace),
        scheduled=len(steps),integrations=result.model.frames,edited_versions=result.edits,
        loops=sum(r.get('loop')=='accepted' for r in trace),revisions=sum(r.get('revised',0) for r in steps),
        map_feedback=sum(int(r.get('map_accepted') or 0) for r in trace),
        **audit,init_ms=init_ms,wall_ms=wall,cpu_s=cpu_s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        allocated=torch.cuda.max_memory_allocated() if a.device=='cuda' else 0,sha=result.model.fingerprint)
    save(out/'done.csv',[totals])
    print(totals,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--v3h',action='store_true',help='use a v3h joint-operator checkpoint')
    for flag in ['legacy','guard','sync','paced','render','feedback','delay']:
        p.add_argument('--'+flag,action='store_true')
    p.add_argument('--anchors',choices=['write','rigid','fixed'],default='fixed')
    p.add_argument('--front',default='full')
    p.add_argument('--window',type=int,default=16)
    p.add_argument('--splits',type=int,default=16)
    p.add_argument('--budget',type=float,default=250.)
    p.add_argument('--stride',choices=(1,2,4),type=int,default=1)
    p.add_argument('--skip-stale',action='store_true')
    p.add_argument('--pipeline',action='store_true')
    p.add_argument('--graph',action='store_true',help='capture fixed CUDA policy at startup')
    p.add_argument('--compact',action='store_true',help='gather attributes and index the support ledger directly')
    p.add_argument('--guard-delay',action='store_true',help='require earlier evidence for newly confirmed proposals')
    p.add_argument('--active',type=int,default=0,help='recent sensor writes for neural context, zero uses the whole map')
    p.add_argument('--renderer',choices=['tiled','gsplat','covariance'],default='gsplat')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args()
    if a.v3h and (a.legacy or not a.model or a.graph):
        p.error('v3h needs its own model without legacy replay or captured v3b graph')
    if a.guard_delay and not a.delay:
        p.error('historical confirmation requires --delay')
    if a.graph and (not a.model or a.device!='cuda' or a.legacy):
        p.error('capture requires a stage-two CUDA model')
    if not 0<=a.active<=a.window:
        p.error('invalid active context size')
    if a.delay and (a.legacy or not a.model):
        p.error('delayed review requires stage-two weights')
    if a.window<2 or a.splits<0 or a.budget<=0 or (a.paced and not a.render) or (a.skip_stale and not a.paced):
        p.error('invalid timing or cache settings')
    run(a)
