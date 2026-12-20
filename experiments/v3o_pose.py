"""Locked decisions. Factor camera saturation and forced removals at identical histories."""
from pathlib import Path
import os,sys
import numpy as np
import cv2,torch
from experiments.v3n_stream import (TRAIN,SEEDS,SCENES,Origins,Ledger,SeedMap,sensor_stream,record,
                                   context,ingest,intervene,select,review,accept,read,policy)
from experiments.v3n_labels import panel,trajectory,effect
from experiments.v3n_coupled import profile
from experiments.v3h_learn_pair_render import image
from experiments.v3h_stream_report import publish
from splatgain.v3_learn_data import packed,project,visibility
from splatgain.v3o_pose import capped,trust,camera
from splatgain.v3n_learn import Policy
from experiments.v3h_render import digest


def previous():
    p=Path(os.environ['PRIOR'])/'run/fit/joint_11/model.pt'
    row,=[r for r in read(Path('results/v3n/models.csv')) if r['arm']=='joint' and r['seed']=='11']
    if digest(p)!=row['model']:raise ValueError('wrong actor')
    chk=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    net=Policy(**chk['cfg']['network'])
    net.load_state_dict(chk['state'])
    return net.eval()


@torch.inference_mode()
def run(s):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=previous()
    data=Path(os.environ['DATA'])
    order=[(i,v) for i,v in sensor_stream(data/'data',s,data/f'tracks/{s}.csv',train=s in TRAIN) if v is not None]
    exclude={int(r['index']) for r in read(data/f'cache/{s}/checked.csv')} if s in TRAIN else set()
    eligible=[t for t,(i,_) in enumerate(order) if 1<=t<len(order)-8 and i not in exclude]
    windows=[eligible[t] for t in np.linspace(0,len(eligible)-1,12,dtype=int)]
    assert len(set(windows))==12
    book,ledger=Origins(),Ledger()
    state=SeedMap(max_additions=3072)
    records=[]
    for t,(i,frame) in enumerate(order):
        prev=state
        state=ingest(prev,frame)
        record(ledger,prev,state)
        book.record(prev,state,i)
        if t not in windows:continue
        x,src,geo,f,table,prior=context(ledger,book,prev,state,frame,order[t-1][1])
        act=select(net(f)[0],f['valid'])
        tentative=intervene(state,x,table,act,prior)
        later=[v for _,v in order[t+1:t+9]]
        middle=later[0]
        e=review(state,tentative,x['ids'],middle)+review(ingest(state,middle),ingest(tentative,middle),x['ids'],later[1])
        costs=e.view(102,2,2).sum(1)
        keep,stats=accept('joint',act,costs)
        fixed=intervene(state,x,table,keep,prior)
        p=packed(state.field)
        xy=project(p,middle)[0][x['ids'].numpy()]
        v=visibility(p,x['ids'].numpy(),middle)
        a=image(p,middle,xy,v)
        b=image(packed(fixed.field),middle,xy,v)
        P,m=profile(x,v,a,b,table,keep,'poseonly')
        full=P.bounded((keep>=0).numpy())[0]
        guard,info=trust(v,b,frame.pose,middle.pose)
        choices={'frozen':np.zeros(6),'cap20':full,'cap5':capped(full,5.),'cap1':capped(full,1.),'trust':guard}
        # The B=0 reference and every treatment have identical later cameras and stencil centers.
        views={h:(u,v) for h,_,u,v in panel(state,x,later,(4,8))}
        reference=trajectory(state,later,views)
        def add(name,field,delta,swapped=0):
            y=trajectory(field,[camera(middle,delta),*later[1:]],views)
            for h,q,z in zip(views,reference,y,strict=True):
                plus,minus,gain,harm,cp,cm,count=effect(q,z).tolist()
                records.append(dict(scene=s,window=windows.index(t),mode=name,h=h,retained=48,
                   moved_mm=1000*np.linalg.norm(delta[:3]),turn_deg=np.rad2deg(np.linalg.norm(delta[3:])),
                   cap20=int(np.linalg.norm(full[:3])>=.0199999),swapped=swapped,**info,
                   correct=int(plus),damaged=int(minus),gain=gain,harm=harm,pixels=int(count)))
        for name,delta in choices.items():add(name,fixed,delta)
        # Mechanism experiment only. Reinstate one rejected positive pair while removing
        # the weakest accepted one, with identical 64 proposed and 48 retained UIDs.
        advantage=costs[:,0]-costs[:,1]
        positive=torch.where((act>=0)&(keep<0)&(advantage>.0001))[0]
        alt=keep.clone()
        if len(positive):
            restore=positive[advantage[positive].argmax()]
            valid=torch.where(keep>=0)[0]
            drop=valid[advantage[valid].argmin()]
            alt[restore]=act[restore]
            alt[drop]=-1
        assert (alt>=0).sum()==24
        add('exchange',intervene(state,x,table,alt,prior),np.zeros(6),int(bool(len(positive))))
        print(s,t,len(records),flush=True)
    publish(data/'output','camera_'+s,records)





def summarize():
    from experiments.v3n_stream import SCENES,read
    from statistics import mean
    out=Path('results/v3o')
    data=Path(os.environ['DATA'])
    summary=[]
    gates=[]
    for s in SCENES:
        rows=read(data/f'output/camera_{s}.csv')
        assert len(rows)==144
        modes=['frozen','cap20','cap5','cap1','trust','exchange']
        for horizon in [4,8]:
            for mode in modes:
                group=[r for r in rows if int(r['h'])==horizon and r['mode']==mode]
                def total(k):return sum(float(v[k]) for v in group)
                assert len(set(r['window'] for r in group))==12 and total('retained')==576
                count=total('pixels')
                summary.append(dict(scene=s,h=horizon,mode=mode,pixels=int(count),windows=len(group),swapped=int(total("swapped")),
                    move_mm=total('moved_mm')/12.,net_pp=100*(total('correct')-total('damaged'))/count,
                    harmed_pp=100*total('damaged')/count,corrected_pp=100*total('correct')/count,
                    improvement_cm=100*(total('gain')-total('harm'))/count))
                if horizon==4 and mode=='trust':
                    for v in group:
                        gates.append({k:v[k] for k in ['scene','window','tiles','rays','rank','votes','cap20','parallax',
                                          'admitted','actual_mm','improvement','reason']})
        assert all(len(set(r['pixels'] for r in rows if r['h']==h and r['window']==w))==1
                   for h in ('4','8') for w in map(str,range(12)))
    publish(out,'camera',summary)
    publish(out,'trust',gates)
    print(len(rows)*7,'paired records',sum(int(r['admitted']) for r in gates),'admitted',
          sum(int(r['cap20']) for r in gates),'saturated')
    for split in [False,True]:
        for h in [4,8]:
            print('training' if split else 'dev',h)
            for m in modes:
                z=[r for r in summary if (r['scene'] in TRAIN)==split and r['h']==h and r['mode']==m]
                print(m,*[round(mean(v[k] for v in z),5) for k in ['move_mm','net_pp','harmed_pp','improvement_cm']])


if __name__=='__main__':
    if sys.argv[1]=='collect':summarize()
    else:run(sys.argv[1])
