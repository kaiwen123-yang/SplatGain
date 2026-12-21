"""Keep the original names and receipts, only share byte-identical immutable outputs inside this round."""
from pathlib import Path
import os,json
from collections import defaultdict
from experiments.v3q_protocol import DATA,PUB,digest,read,publish


def share(a,b):
    for p in (a,b):
        assert p.resolve()==p and p.is_relative_to(DATA) and p.is_file()
    if a.stat().st_size!=b.stat().st_size:return 0
    signature=digest(a)
    if digest(b)!=signature:return 0
    if a.samefile(b):return b.stat().st_size
    assert b.stat().st_nlink==1
    temp=b.with_suffix('.identical')
    assert not temp.exists()
    os.link(a,temp)
    assert temp.samefile(a)
    temp.replace(b)
    assert b.samefile(a) and digest(b)==signature
    return b.stat().st_size


def run():
    assert DATA.resolve()==DATA and DATA.parent.name=='SplatGain-v3q'
    rows=read(PUB/'seals.csv')
    assert len(rows)==371
    classes=defaultdict(list)
    for r in rows:
        d=DATA/f"maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert json.loads((d/'done.json').read_text())['output_sha']==r['map_sha']
        classes[r['scene'],r['map_sha']].append(d)
    result=[]
    for (s,stamp),group in classes.items():
        origin=group[0]
        for d in group[1:]:
            values={}
            for k,t in [('map','map.npz'),('events','events.csv'),('edit','edit.npz')]:
                values[k]=share(origin/t,d/t)
            for k,t in [('masks','correct.bin'),('views','per_view.csv')]:
                base=DATA/'scores'/s
                values[k]=share(base/origin.name/t,base/d.name/t)
            result.append(dict(scene=s,origin=origin.name,second=d.name,sha=stamp,**values))
    if result:publish(PUB,'identical',result)
    print('distinct',len(classes),'duplicates',len(result),
          'shared',sum(v[k] for v in result for k in ['map','events','edit','masks','views']))


if __name__=='__main__':run()
