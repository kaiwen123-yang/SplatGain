"""Share same-shape rows, never remove variable-size maps or outside controls."""
import os,sys,json
from pathlib import Path
from experiments.v3m_storage import share
from experiments.v3o_siblings import share as compare_siblings
from experiments.v3h_render import digest
from experiments.v3h_stream_report import publish,read

ROOT=Path(os.environ['COR'])
OUT=Path(os.environ['DATA'])/'output'


def run(n):
    assert ROOT.resolve()==ROOT and ROOT.name=='corridor' and ROOT.parent.name=='SplatGain-v3p'
    fold=ROOT/f'maps/{n}'
    def get(a):
        p=fold/f'maps/{a}/field.npz'
        assert p.is_relative_to(fold/'maps') and p.resolve()==p and p.stat().st_nlink==1
        receipt=json.loads((fold/f'vis/{a}/rendered.json').read_text())
        assert receipt['fold']==n and receipt['arm']==a and digest(p)==receipt['model']
        return p,receipt['model']
    rows=[]
    for parent,category in [('old','fixedold_decisions'),('coupled','variable_decisions')]:
        original,ref=get(parent)
        eligible=[original]
        block=[]
        for r in read(fold/f'{category}.csv'):
            p,sha=get(r['arm'])
            block.append((p,sha,r['arm']))
            if p.stat().st_size==original.stat().st_size:eligible.append(p)
        first={p:share(original,p) for p in eligible[1:]}
        more=dict(zip(eligible,compare_siblings(eligible),strict=True))
        assert digest(original)==ref
        for p,sha,name in block:
            assert digest(p)==sha
            rows.append(dict(arm=name,fold=n,reference=parent,size=p.stat().st_size,
                      same_size=int(p in eligible),shared=first.get(p,0)+more.get(p,0),sha=sha))
    assert len(rows)==8
    publish(OUT,f'other_{n}',rows)
    print(n,len(rows),sum(r['shared'] for r in rows))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        rows=sum([read(OUT/f'other_{n}.csv') for n in (1,2,3)],[])
        assert len(rows)==24
        publish(Path('results/v3p'),'storage_other',rows)
        print(sum(int(r['shared']) for r in rows))
    else:run(int(sys.argv[1]))
