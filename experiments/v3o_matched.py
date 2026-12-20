"""Preserve the same UID set across policies and follow subsequent ordinary and competing edits."""
from pathlib import Path
import os,sys
import numpy as np
import torch
import cv2
from experiments.v3o_stream import (TRAIN,SEEDS,SCENES,Origins,Ledger,SeedMap,sensor_stream,record,
            context,ingest,propose,assess,evidence,actual_view,apply_plan,load,name)
from experiments.v3o_labels import panel,trajectory,difference
from experiments.v3o_overlap import competitors,additional
from experiments.v3h_stream_report import publish,read
from splatgain.v3_learn_data import packed,project
from scipy.spatial import cKDTree


def request(state,x,frame):
    # A common set of new requests, independent of the policy and excluding its 204 UIDs.
    p=packed(state.field)
    uv,z=project(p,frame)
    ok=(z>.3)&(z<8.)&(uv[:,0]>=0)&(uv[:,0]<160)&(uv[:,1]>=0)&(uv[:,1]<120)
    ok[x['ids'].numpy()]=False
    candidates=np.flatnonzero(ok)
    if not len(candidates):return torch.empty(0,dtype=torch.long)
    keys=x['ids'].numpy()
    d,idx=cKDTree(uv[candidates]).query(uv[keys],k=min(8,len(candidates)))
    others=candidates[np.asarray(idx).reshape(len(keys),-1)]
    gap=abs(z[others]-z[keys,None])
    d=np.asarray(d).reshape(others.shape)
    usable=(d<=3.)&(gap<.15)
    merit=d+.4*gap/.05
    order=others[usable][np.argsort(merit[usable],kind='stable')]
    chosen=list(dict.fromkeys(order.tolist()))[:64]
    return torch.tensor(chosen,dtype=torch.long)


@torch.inference_mode()
def run(scene,extra=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    data=Path(os.environ['DATA'])
    frames=[(i,v) for i,v in sensor_stream(Path('data'),scene,Path(f'tracks/{scene}.csv'),train=scene in TRAIN) if v is not None]
    excluded={int(r['index']) for r in read(Path(f'cache/{scene}/checked.csv'))} if scene in TRAIN else set()
    eligible=[i for i,(j,_) in enumerate(frames) if j not in excluded and 1<=i<len(frames)-8]
    windows=[eligible[j] for j in np.linspace(0,len(eligible)-1,8,dtype=int)]
    if extra:
        from experiments.v3o_dense_fit import load as dense_load
        networks={(a,k):dense_load(a,k,'cpu') for a in ['dense','densemlp'] for k in SEEDS}
    else:networks={(a,k):load(a,k,'cpu') for a in ['surface','mlp','passive'] for k in SEEDS}
    jobs=list(networks) if extra else [('direct',0),('directwait',0)]+[(a,k) for a in ['surface','mlp','passive','blind','wait','mlpwait'] for k in SEEDS]
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    records=[]
    for pos,(i,fr) in enumerate(frames):
        prev=state
        state=ingest(prev,fr)
        record(ledger,prev,state)
        book.record(prev,state,i)
        if pos not in windows:continue
        x,src,f,table,kinds,prior=context(ledger,book,prev,state,fr,frames[pos-1][1])
        plans=[propose(f,networks.get((name(a),k)),a) for a,k in jobs]
        later=[v for _,v in frames[pos+1:pos+9]]
        kept=[]
        for (a,k),action in zip(jobs,plans,strict=True):
            trial=apply_plan(state,x,f,table,kinds,action,prior)
            first=evidence(f,*actual_view(state,trial,x,later[0]))
            second=evidence(f,*actual_view(ingest(state,later[0]),ingest(trial,later[0]),x,later[1]))
            final,stats=assess(f,action,(first+second)*.5,networks.get((name(a),k)),a)
            assert int(f['weight'][final>=0].sum())==24
            kept.append(final)
        # No h=4 or h=8 observations enter these two decisions.
        others=request(state,x,later[1])
        views={h-2:(c,v) for h,_,c,v in panel(state,x,later,(4,8))}
        def both(model):
            start=ingest(ingest(model,later[0]),later[1])
            altered,writes=additional(start,others,later[1],later[0])
            return [trajectory(start,later[2:],views),trajectory(altered,later[2:],views)],writes
        ref,r_count=both(state)
        for (a,k),plan,commit in zip(jobs,plans,kept,strict=True):
            output,count=both(apply_plan(state,x,f,table,kinds,commit,prior))
            for lane,(y,z) in enumerate(zip(ref,output,strict=True)):
                for h,fx in zip((4,8),difference(y,z).numpy(),strict=True):
                    records.append(dict(scene=scene,window=windows.index(pos),method=a,seed=k,h=h,
                          added=lane,offer=int(f['weight'][plan>=0].sum())*2,retained=48,
                          competing=count if lane else 0,baseline=r_count if lane else 0,
                          correct=int(fx[0]),damage=int(fx[1]),gain=fx[2],harm=fx[3],valid=int(fx[6])))
        print(scene,pos,len(records),flush=True)
    assert len(records)==(192 if extra else 640)
    publish(data/'output',('dense_same_' if extra else 'same_')+scene,records)


def collect(extra=False):
    rows=[]
    for s in SCENES:
        records=read(Path('output')/(('dense_same_' if extra else 'same_')+s+'.csv'))
        assert len(records)==(192 if extra else 640)
        for method in sorted({r['method'] for r in records}):
            for lane in (0,1):
                for h in (4,8):
                    selected=[q for q in records if q['method']==method and int(q['h'])==h and int(q['added'])==lane]
                    def total(k):return sum(float(q[k]) for q in selected)
                    n=total('valid')
                    rows.append(dict(scene=s,arm=method,competing=lane,h=h,windows=len(selected),
                        matched_48=int(total('retained')==len(selected)*48),initial=total('offer')/len(selected),
                        subsequent=total('competing')/len(selected),reference=total('baseline')/len(selected),
                        correction_pp=100*total('correct')/n,harm_pp=100*total('damage')/n,
                        net_pp=100*(total('correct')-total('damage'))/n,
                        gain_cm=100*(total('gain')-total('harm'))/n))
    publish(Path(__file__).resolve().parents[1]/'results/v3o','dense_matched' if extra else 'matched',rows)
    for m in (['dense','densemlp'] if extra else ['surface','direct','mlp','wait','passive','blind']):
        for h in (4,8):
            q=[x for x in rows if x['scene'] not in TRAIN and x['arm']==m and x['h']==h and x['competing']==1]
            print(m,h,*[round(float(np.mean([x[k] for x in q])),6) for k in ['net_pp','harm_pp','gain_cm']])


def check_pairs():
    totals=[]
    for s in SCENES:
        q=read(Path('output')/f'same_{s}.csv')+read(Path('output')/f'dense_same_{s}.csv')
        assert len(q)==832
        for lane in (0,1):
            for h in (4,8):
                keep=[r for r in q if int(r['added'])==lane and int(r['h'])==h]
                controls=['direct','mlp','passive','blind','wait','dense','densemlp']
                delta={a:[] for a in controls}
                for w in range(8):
                    block=[r for r in keep if int(r['window'])==w]
                    assert len(block)==26 and len({(r['valid'],r['baseline'],r['retained']) for r in block})==1
                    assert all(r['retained']=='48' and (r['method'].endswith('wait') or r['offer']=='64') for r in block)
                    net={(r['method'],int(r['seed'])):int(r['correct'])-int(r['damage']) for r in block}
                    assert len(net)==26
                    for a in controls:
                        for seed in SEEDS:
                            delta[a].append(net['surface',seed]-net[a,0 if a=='direct' else seed])
                for a,d in delta.items():
                    totals.append(dict(scene=s,control=a,competing=lane,h=h,wins=sum(x>0 for x in d),
                                  losses=sum(x<0 for x in d),ties=d.count(0)))
    publish(Path(__file__).resolve().parents[1]/'results/v3o','prefix_pairs',totals)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect('--dense' in sys.argv)
    elif sys.argv[1]=='check':check_pairs()
    else:run(sys.argv[1],'--dense' in sys.argv)
