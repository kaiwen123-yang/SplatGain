"""Secondary control. Reuse the direct policy's actual accepted poses in other editors."""
import os,sys,json,fcntl,time
from contextlib import contextmanager
from pathlib import Path
from dataclasses import replace
import numpy as np
import cv2,torch
from experiments import v3o_stream as engine
from experiments.v3h_stream_report import read,publish

DATA=Path(os.environ['DATA'])
ROOT=DATA/'transfer'
PUB=Path(__file__).resolve().parents[1]/'results/v3o'
PREV=Path(os.environ['PREV'])/'run'
CONTROLS=[('plain',0)]+[(a,k) for k in engine.SEEDS for a in ('trust','mlptrust')]
ORDER=['2_xyz','3_long_office_household','2_desk','1_room','1_xyz','1_desk','1_desk2']


def setup():
    ROOT.mkdir(exist_ok=True)
    for k in ['maps','scores','locks','motion']:(ROOT/k).mkdir(exist_ok=True)
    for k in ['tracks','external','src','data','fit']:
        p=ROOT/k
        if not p.exists():
            try:p.symlink_to(DATA/k)
            except FileExistsError:pass
        assert p.resolve()==(DATA/k).resolve()
    os.chdir(ROOT)


@contextmanager
def motion(policy):
    # Single experiment per process. Do not alter the sealed stream writer on disk.
    original=engine.move
    try:
        engine.move=policy
        yield
    finally:engine.move=original


def capture(s):
    setup()
    ids,poses,logs=[],[],[]
    original=engine.move
    def store(arm,x,f,plan,first,fr,v,A,B):
        corrected, info=original(arm,x,f,plan,first,fr,v,A,B)
        ids.append(fr.fingerprint)
        poses.append(corrected.pose.copy())
        logs.append(info)
        return corrected,info
    expected=DATA/f'maps/{s}/directtrust_0'
    source=ROOT/f'maps/{s}/directtrust_0'
    seal=ROOT/f'motion/{s}.npz'
    if seal.exists():return
    verified=json.loads((expected/'done.json').read_text())
    original_sha='96e10608926fa5409f3768947419ed5ee58723b84918a3995a8ce341ab0696fc'
    current_sha=engine.digest(Path(engine.__file__))
    assert verified['writer'] in (original_sha,current_sha)
    with motion(store):engine.run(s,'directtrust',0)
    check=json.loads((source/'done.json').read_text())
    assert check==dict(verified,writer=current_sha)
    assert engine.digest(source/'events.csv')==engine.digest(expected/'events.csv')
    assert len(ids)==verified['writes']//2-1 and len(set(ids))==len(ids)
    assert engine.SeedMap.load(source/'map.npz').fingerprint==verified['output_sha']
    assert engine.SeedMap.load(expected/'map.npz').fingerprint==verified['output_sha']
    copy=source/'map.npz'
    assert copy.resolve()==copy and copy.is_relative_to(ROOT/'maps') and copy.stat().st_nlink==1
    link=source/'reproduced.link'
    os.link(expected/'map.npz',link)
    link.replace(copy)
    assert copy.samefile(expected/'map.npz')
    with seal.with_suffix('.part').open('xb') as h:
        np.savez(h,ids=ids,poses=poses,log=json.dumps(logs,default=lambda x:x.item()),sha=verified['output_sha'],
                 recorded_writer=verified['writer'],replayed_writer=current_sha)
    seal.with_suffix('.part').rename(seal)
    print(s,len(ids),sum(d['admitted'] for d in logs),verified['output_sha'],flush=True)


def plain(s,sequence):
    track=Path('tracks')/(s+'.csv')
    frozen,state=engine.SeedMap(max_additions=3072),engine.SeedMap(max_additions=3072)
    j=planned=0
    for i,fr in engine.sensor_stream(Path('data'),s,track,train=s in engine.TRAIN):
        planned+=1
        if fr is None:continue
        frozen=engine.ingest(frozen,fr)
        if fr.fingerprint in sequence:
            fr=replace(fr,pose=sequence[fr.fingerprint][0])
            j+=1
        state=engine.ingest(state,fr)
    assert j==len(sequence)
    b,=read(PREV/f'maps/{s}/plain_0/sealed.csv')
    assert b['output_sha']==frozen.fingerprint and b['track_sha']==engine.digest(track)
    final=ROOT/f'maps/{s}/plain_0'
    final.mkdir(parents=True,exist_ok=False)
    engine.checkpoint(final/'map.npz',state)
    cfg=dict(scene=s,arm='plain',seed=0,track_sha=engine.digest(track),output_sha=state.fingerprint,
             points=len(state.counts),writes=state.frames,planned=planned,writer=engine.digest(Path(__file__)))
    engine.save(final/'sealed.csv',[cfg])
    (final/'done.json').write_text(json.dumps(cfg))


def replay(s,a,k):
    with np.load(ROOT/f'motion/{s}.npz',allow_pickle=False) as z:
        sequence=dict(zip(z['ids'].tolist(),z['poses'],strict=True))
        info=json.loads(str(z['log']))
    clock=list(sequence)
    if a=='plain':
        plain(s,{key:(v,meta) for (key,v),meta in zip(sequence.items(),info,strict=True)})
        return
    count=0
    def fixed(arm,x,f,plan,first,fr,v,A,B):
        nonlocal count
        token=fr.fingerprint
        assert token==clock[count]
        row=info[count]
        count+=1
        return replace(fr,pose=sequence[token]),row
    with motion(fixed):engine.run(s,a,k)
    assert count==len(sequence)
    assert [v['admitted'] for v in read(ROOT/f'maps/{s}/{a}_{k}/events.csv')[:-1]]==[str(r['admitted']) for r in info]


def worker():
    from experiments.v3o_controls import metric,evaluate
    setup()
    torch.cuda.set_per_process_memory_fraction(.036)
    model=metric()
    while True:
        pending=set()
        for a,k in CONTROLS:
            for s in ORDER:
                if not (ROOT/f'motion/{s}.npz').exists():
                    pending.add(s)
                    continue
                d=ROOT/f'maps/{s}/{a}_{k}'
                z=ROOT/f'scores/{s}/{a}_{k}'
                if (z/'summary.csv').exists():continue
                with open(ROOT/f'locks/{s}_{a}_{k}','a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if (z/'summary.csv').exists():continue
                    if not (d/'done.json').exists():replay(s,a,k)
                    z.mkdir(parents=True,exist_ok=True)
                    evaluate(s,a,k,d,z,model,save_views=False)
                    print(s,a,k,'checked',flush=True)
        if not pending:return
        for s in pending:
            receipt=Path(os.environ['BASE'])/f'log/sgo_recap_{s}.exit'
            if receipt.exists() and not (ROOT/f'motion/{s}.npz').exists():
                raise ValueError('missing source motion '+s)
        time.sleep(6)


def collect():
    rows=[]
    for s in engine.SCENES:
        seal=ROOT/f'motion/{s}.npz'
        with np.load(seal,allow_pickle=False) as block:
            total=len(block['ids'])
            count=sum(int(x['admitted']) for x in json.loads(str(block['log'])))
            ref=str(block['sha'])
            recorded,writer=str(block['recorded_writer']),str(block['replayed_writer'])
        for a,k in [('directtrust',0)]+CONTROLS:
            base={'trust':'surface','directtrust':'direct','mlptrust':'mlp','plain':'plain'}[a]
            parent=PREV if a=='plain' else DATA
            frozen,=read(parent/f'scores/{s}/{base}_{k}/summary.csv')
            auto,=read(parent/f'scores/{s}/{a}_{k}/summary.csv')
            donor=DATA if a=='directtrust' else ROOT
            moved,=read(donor/f'scores/{s}/{a}_{k}/summary.csv')
            if a=='directtrust':assert moved['map_sha']==ref
            assert all(frozen[q]==auto[q]==moved[q] for q in ('queries','track','writes','valid','views','gsplat'))
            model=ROOT/f'maps/{s}/{a}_{k}'
            data=json.loads((model/'done.json').read_text())
            assert moved['map_sha']==data['output_sha']
            if a!='plain':
                source=read(DATA/f'maps/{s}/directtrust_0/events.csv')
                original=read(DATA/f'maps/{s}/{base}_{k}/events.csv')
                events=read(model/'events.csv')
                assert len(events)==total+1
                for u,v,w in zip(events,source,original,strict=True):
                    assert all(u[q]==v[q]==w[q] for q in ['index','writes','rolled','retained'])
                    assert all(u[q]==v[q] for q in ['admitted','shift_mm','turn_deg'])
                assert data['model']==json.loads((DATA/f'maps/{s}/{base}_{k}/done.json').read_text())['model']
            stats={}
            for key in ['points','ok10_pct','mae_cm','capped_cm','miss_pct','edge10_pct','psnr','ssim','lpips']:
                for name,x in [('frozen',frozen),('own',auto),('shared',moved)]:
                    stats[name+'_'+key]=float(x[key])
            rows.append(dict(scene=s,arm=base,seed=k,windows=total,accepted=count,track=moved['track'],
                         recorded_writer=recorded,replayed_writer=writer,shared_motion=engine.digest(seal),map_sha=moved['map_sha'],**stats))
    assert len(rows)==56
    publish(PUB,'transfer',rows)
    for dev in [True,False]:
        for a in ['direct','plain','surface','mlp']:
            group=[r for r in rows if r['arm']==a and r['scene'].startswith('1_')==dev]
            print(dev,a,*[round(float(np.mean([r[v+'_'+m] for r in group])),6)
                     for m in ['ok10_pct','capped_cm','psnr'] for v in ['frozen','own','shared']])


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='work':worker()
    else:capture(sys.argv[1])
