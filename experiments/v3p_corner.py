"""Complete a two-by-two camera and structure comparison. These controls are supplementary."""
import os,sys,json
import torch,cv2
import numpy as np
from experiments import v3p_stream as engine
from experiments.v3p_protocol import DATA,PUB,read,publish,digest,SCENES
from splatgain.v3_learn_data import DEV,TRAIN

ARMS={'fixedold':('coupled','freeze','old'),'mlpfixedold':('mlp','mlpfix','mlpold'),
      'directfixedold':('direct','directfix','directold')}
JOBS=[(a,k) for k in engine.SEEDS for a in ('fixedold','mlpfixedold')]+[('directfixedold',0)]
from pathlib import Path
COR=Path(os.environ['COR'])


def install():
    # Private interpreter. Only add aliases to the two existing control sets.
    old_key=engine.key
    engine.key=lambda a:ARMS[a][0] if a in ARMS else old_key(a)
    engine.FREEZE=(*engine.FREEZE,*ARMS)
    engine.NOSPLIT=(*engine.NOSPLIT,*ARMS)
    engine.GRID=JOBS


def board(n):
    from experiments import v3p_board as b
    from experiments.v3o_render import score,metric
    b.NOSPLIT=engine.NOSPLIT
    b.FREEZE=engine.FREEZE
    b.build(n,tuple(ARMS),(),'fixedold_decisions',engine.model,engine.key)
    net=metric()
    for a in ARMS:score(n,a,net,reference='surface')


def row(scene,a,seed,data,sha):
    full,freeze,old,none=[float(r['ok10_pct']) for r in data]
    meta=data[3]
    assert all(r['valid']==meta['valid'] and r['views']==meta['views'] for r in data)
    return dict(scene=scene,arm=a,seed=seed,views=meta['views'],valid=meta['valid'],mae_cm=meta['mae_cm'],
                psnr=meta['psnr'],lpips=meta['lpips'],neither=none,pose_only=old,child_only=freeze,both=full,
                pose_without_child=old-none,pose_with_child=full-freeze,child_without_pose=freeze-none,
                child_with_pose=full-old,interaction_pp=full-old-freeze+none,fixed_old_map=sha)


def collect():
    results=[]
    for s in SCENES:
        for a,k in JOBS:
            d=DATA/f'maps/{s}/{a}_{k}'
            receipt=json.loads((d/'done.json').read_text())
            assert engine.SeedMap.load(d/'map.npz').fingerprint==receipt['output_sha']
            assert digest(d/'events.csv')==receipt['events']
            ev=read(d/'events.csv')
            assert all(int(v['writes'])==64 and int(v['old'])==(64 if int(v['tail']) else 48)
                       and int(v['new'])==int(v['shifted'])==int(v['initial_new'])==0 for v in ev)
            data=[read(DATA/f'scores/{s}/{name}_{k}/summary.csv')[0] for name in (*ARMS[a],a)]
            assert all(all(q[t]==data[0][t] for t in ('track','queries','gsplat','writes')) for q in data)
            for name in ARMS[a]:
                m=json.loads((DATA/f'maps/{s}/{name}_{k}/done.json').read_text())
                assert m['model']==receipt['model']
            assert receipt['output_sha']==data[3]['map_sha']
            results.append(row(s,a,k,data,receipt['output_sha']))
    for i in (1,2,3):
        base=COR/f'maps/{i}'
        for a in ARMS:
            names=(*ARMS[a],a)
            meta=[json.loads((base/f'vis/{name}/rendered.json').read_text()) for name in names]
            assert all(all(q[t]==meta[0][t] for t in ('inputs','views','gsplat','queries','track','K')) for q in meta)
            assert digest(base/f'maps/{a}/field.npz')==meta[-1]['model']
            summaries=[read(base/f'vis/{name}/summary.csv')[0] for name in names]
            receipts=[json.loads((base/f'maps/{name}/done.json').read_text()) for name in names]
            assert all(all(q[t]==receipts[0][t] for t in ('model','sites','writes','retained')) for q in receipts)
            assert not any(receipts[-1][q] for q in ('shifted','new','initial_new'))
            results.append(row(f'lap{i}',a,0 if a=='directfixedold' else 11,summaries,meta[-1]['model']))
    assert len(results)==58
    publish(PUB,'factorial',results)
    for group,scenes in [('dev',DEV),('training',TRAIN),('corridor',['lap1','lap2','lap3'])]:
        for a in ARMS:
            q=[v for v in results if v['scene'] in scenes and v['arm']==a]
            w=[int(v['valid']) if group=='corridor' else 1 for v in q]
            print(group,a,*[round(float(np.average([v[t] for v in q],weights=w)),6) for t in
              ('neither','pose_only','child_only','both','interaction_pp')])


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    install()
    if sys.argv[1]=='map':engine.worker()
    elif sys.argv[1]=='score':
        from experiments import v3p_eval as e
        e.REF=[]
        e.GRID=JOBS
        e.run(int(sys.argv[2]),3)
    elif sys.argv[1]=='collect':collect()
    else:board(int(sys.argv[1]))
