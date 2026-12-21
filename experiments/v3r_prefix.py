"""Rebuild ordinary-fusion prefixes at the frozen v3p times. Do not clone sensor arrays."""
from pathlib import Path
import os,sys
import numpy as np
import torch,cv2
from experiments.v3p_protocol import DATA,SCENES,TRAIN,SeedMap,sequence,read,publish,digest
from experiments.v3p_act import cached
from splatgain.v3_learn_data import packed

VP=Path(os.environ['VP'])
PUB=Path(__file__).resolve().parents[1]/'results/v3r'


def restore(s):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    stamp,seq=sequence(s)
    rows=[r for r in read(PUB.parent/'v3p/prefixes.csv') if r['scene']==s and r['role']=='diagnostic']
    times={int(r['index']):r for r in rows}
    assert len(times)==8
    state=SeedMap(max_additions=3072)
    folder=DATA/'prefix'/s
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for i,fr in seq.items():
        state.update(fr)
        if i not in times:continue
        r=times[i]
        assert state.fingerprint==r['state'] and r['track']==stamp
        for kind in ('pt','ray'):
            target=folder/f'{i}.{kind}'
            origin=VP/f'run/prefix/{s}/{i}.{kind}'
            if not target.exists():target.symlink_to(origin)
            assert target.samefile(origin)
        obj=torch.load(folder/f'{i}.pt',weights_only=True,map_location='cpu')
        assert obj['meta']['role']==r['role'] and len(obj['later'])==8 and min(obj['later'])>i
        assert torch.equal(packed(state.field)[obj['x']['ids']],obj['x']['p'])
        pj=cached(s,i,obj)
        assert pj.inputs['moment'].shape==(102,6,10,10)
        dst=folder/f'{i}.npz'
        if not dst.exists():
            tmp=dst.with_suffix('.working')
            state.save(tmp)
            tmp.rename(dst)
        assert SeedMap.load(dst).fingerprint==r['state']
        records.append(dict(scene=s,index=i,role=r['role'],state=r['state'],source=r['source'],
                     rays=digest(folder/f'{i}.ray'),sensor=stamp,bytes=dst.stat().st_size))
    assert len(records)==len(rows)
    baseline,=read(VP/f'run/scores/{s}/plain_0/summary.csv')
    assert state.fingerprint==baseline['map_sha']
    publish(DATA/'output','prefix_'+s,records)
    print('verified',s,len(records),flush=True)


def collect():
    q=sum([read(DATA/f'output/prefix_{s}.csv') for s in SCENES],[])
    assert len(q)==56 and all(r['role']=='diagnostic' for r in q)
    assert all(v['scene'] in TRAIN for v in q if v['role']=='fit')
    publish(PUB,'prefixes',q)
    print('verified',len(q),sum(int(r['bytes']) for r in q))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:restore(sys.argv[1])
