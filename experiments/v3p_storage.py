"""Verify digests before and after XFS compares matching regions. Only current sealed outputs qualify."""
from pathlib import Path
from collections import defaultdict
import os,json,sys
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3m_storage import share as primary
from experiments.v3o_siblings import share as secondary

ROOT=Path(os.environ['COR'])
OUT=Path(os.environ['DATA'])/'output'


def run(n,extended):
    assert ROOT.resolve()==ROOT and ROOT.name=='corridor' and ROOT.parent.name=='SplatGain-v3p'
    acts=read(ROOT/f'maps/{n}/decisions.csv')
    if extended:acts=read(ROOT/f'maps/{n}/revisit_decisions.csv')
    assert len(acts)==(2 if extended else 16)
    result=[]
    for stage in (['maps'] if extended else ['maps','limit']):
        groups=defaultdict(list)
        root=ROOT/stage/str(n)
        for rec in acts:
            arm=rec['arm'] if stage=='maps' else 'limit_'+rec['arm']
            path=root/'maps'/arm/'field.npz'
            if not path.exists() and stage=='limit':continue
            assert path.resolve()==path and path.is_relative_to(root/'maps') and path.stat().st_nlink==1
            receipt=json.loads((root/f'vis/{arm}/rendered.json').read_text())
            assert receipt['arm']==arm and receipt['fold']==n and digest(path)==receipt['model']
            groups[path.stat().st_size].append((arm,path,receipt['model']))
        for group in groups.values():
            if extended:
                parent=root/'maps/coupled/field.npz'
                assert parent.resolve()==parent and digest(parent)==json.loads((root/'vis/coupled/rendered.json').read_text())['model']
            else:parent=group[0][1]
            paths=[v[1] for v in group]
            main=[primary(parent,p) for p in paths]
            extra=secondary(([parent] if extended else [])+paths)
            if extended:extra=extra[1:]
            for (arm,p,sha),x,y in zip(group,main,extra,strict=True):
                assert digest(p)==sha and x+y<=p.stat().st_size
                result.append(dict(fold=n,arm=arm,size=p.stat().st_size,first=x,secondary=y,sha=sha))
    assert len(result)==(2 if extended else 20)
    publish(OUT,('extra_share_' if extended else 'share_')+str(n),result)
    print(n,len(result),sum(v['first']+v['secondary'] for v in result),flush=True)


def collect():
    rows=sum([read(OUT/f'{prefix}share_{i}.csv') for prefix in ('','extra_') for i in (1,2,3)],[])
    assert len(rows)==66
    publish(Path('results/v3p'),'storage',rows)
    print('shared',sum(int(r['first'])+int(r['secondary']) for r in rows))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]),'--extra' in sys.argv)
