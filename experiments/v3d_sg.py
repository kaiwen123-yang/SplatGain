"""One process: RGB-D only, causal tracking/map feedback then terminal D5 on its own anchors."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import cv2
import torch

from experiments.v3d_input import records
from experiments.v3_map_fit import prepare,setup,Keyframes,schedule,snapshot
from experiments.v3_map_seed import low
from experiments.v3b_report import save
from splatgain.stream import SensorFrame
from splatgain.real.sequence import Frame
from splatgain.v3b_track import Frontend
from splatgain.v3b_atlas import Atlas


def run(root,out,*,tracking_check=False):
    setup()
    cv2.setRNGSeed(0)
    front=Frontend(mode='full',horizon=16,capacity=160,loop_stride=16)
    atlas=Atlas.empty(16)
    history={}
    issued=[]
    start=perf_counter()
    for r in records(root):
        i=int(r['id'])
        rgb=cv2.imread(str(root/r['rgb']),cv2.IMREAD_COLOR)
        depth=cv2.imread(str(root/r['depth']),cv2.IMREAD_UNCHANGED)
        if rgb.shape!=(480,640,3) or depth.dtype!=np.uint16 or depth.shape!=(480,640):
            raise ValueError('sensor grid')
        frame=SensorFrame(str(i),r['timestamp'],np.array(r['K'],float),
                          cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB).astype('f')/255.,depth.astype('f')/5000.)
        if i%8==0 and atlas.key>=0:
            front.attach_map(atlas.model)
        T,updates,info=front.push(i,frame)
        issued.append(dict(index=i,ns=round(frame.time*1e9),status=info['status'],
                           T_wc=json.dumps(T.tolist(),separators=(',',':')) if T is not None else '',
                           loop=info['loop'],recovery=info['recovery'],revised=len(updates),
                           rays=info['map_rays'],accepted=info['map_accepted']))
        if T is None:
            continue
        if i%8==0:
            if any(j not in history or j>=i for j in updates):
                raise ValueError('invalid historical revision')
            atlas,report=atlas.revise(updates,'fixed')
            if report['outside']:
                raise ValueError('revision outside history')
            for j,pose in updates.items():
                history[j]=replace(history[j],pose=pose.copy())
            view=Frame(frame.uid,frame.time,frame.K,T.copy(),frame.rgb,frame.depth)
            history[i]=view
            atlas,_=atlas.integrate(i,low(view,T))
        if i%320==0:
            print(i,len(history),len(atlas.uid),round(perf_counter()-start,2),flush=True)
    streaming=perf_counter()-start
    save(out/'issued.csv',issued)
    for row in issued:
        i=row['index']
        if i in history:
            row['T_wc']=json.dumps(history[i].pose.tolist(),separators=(',',':'))
    save(out/'corrected.csv',issued)
    # A CPU repeatability pass can be run while the accelerator is reserved.
    # It is never recorded as a timed full-system result.
    if tracking_check:
        print('CPU trace check',len(issued),len(history),flush=True)
        return
    views=list(history.values())
    model=atlas.model
    window=Keyframes.from_frames(views)
    opt,counts,_,_=prepare(model,window,5)
    batches=schedule(views,32)
    for batch in batches:
        loss=opt.step(window.sample(batch))
        if not torch.isfinite(loss):
            raise ValueError('invalid terminal loss')
    result=snapshot(model,opt.p,counts)
    torch.cuda.synchronize()
    result.save(out/'map.npz')
    meta=dict(attempts=len(issued),poses=sum(bool(r['T_wc']) for r in issued),
              loops=sum(r['loop']=='accepted' for r in issued),
              map_feedback=sum(int(r['accepted']) for r in issued),
              revisions=sum(r['revised'] for r in issued),steps=32,
              seen=len({i for batch in batches for i in batch}),integrated=len(history),
              points=len(result.counts),stream_s=streaming,internal_s=perf_counter()-start)
    (out/'system.json').write_text(json.dumps(meta)+'\n')
    print(meta)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tracking-check',action='store_true')
    args=parser.parse_args()
    run(args.root,args.out,tracking_check=args.tracking_check)
