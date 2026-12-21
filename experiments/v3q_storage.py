"""Coalesce equal blocks within the current fold, including common prefixes of unequal fields."""
import os,sys,json
from pathlib import Path
from contextlib import ExitStack
from experiments.v3q_protocol import PUB,DATA,digest,read,publish
from experiments.v3o_siblings import apply,STEP,LENGTH
from splatgain.v3q_policy import NAMES,LIMITED

C=Path(os.environ['COR'])


def share(paths):
    assert len({p.stat().st_ino for p in paths})==len(paths)
    totals=[0]*len(paths)
    with ExitStack() as stack:
        files=[stack.enter_context(p.open('r+b')) for p in paths]
        for offset in range(0,max(p.stat().st_size for p in paths),LENGTH):
            blocks=[f.read(LENGTH) for f in files]
            end=max(map(len,blocks))//STEP*STEP
            active={}
            for pos in range(0,end,STEP):
                seen={};links={}
                for j,block in enumerate(blocks):
                    payload=block[pos:pos+STEP]
                    if len(payload)!=STEP:continue
                    parent=seen.setdefault(payload,j)
                    if parent!=j:links[j]=parent
                for j,(parent,start) in list(active.items()):
                    if links.get(j)!=parent:
                        totals[j]+=apply(files,parent,j,start,offset+pos)
                        del active[j]
                for j,parent in links.items():active.setdefault(j,(parent,offset+pos))
            for j,(parent,start) in active.items():totals[j]+=apply(files,parent,j,start,offset+end)
    return totals


def run(n,extra):
    assert C.resolve()==C and C.name=='corridor' and C.parent.name=='SplatGain-v3q'
    rows=[]
    methods=[('maps',NAMES),('limit',['limit_'+v for v in LIMITED])]
    if extra:methods=[('maps',('sight','sightdirect','sightmlp','veto','vetodirect','vetomlp'))]
    for mode,arms in methods:
        root=C/mode/str(n)
        paths=[root/f'maps/{k}/field.npz' for k in arms]
        seals=[]
        for p,k in zip(paths,arms,strict=True):
            assert p.resolve()==p and p.is_relative_to(root/'maps') and p.stat().st_nlink==1
            q=json.loads((root/f'vis/{k}/rendered.json').read_text())
            assert q['arm']==k and q['fold']==n and digest(p)==q['model']
            seals.append(q['model'])
        for p,k,b,sha in zip(paths,arms,share(paths),seals,strict=True):
            assert digest(p)==sha
            rows.append(dict(fold=n,arm=k,size=p.stat().st_size,shared=b,sha=sha))
    publish(DATA/'output',('additional_' if extra else '')+f'share_{n}',rows)
    print(n,len(rows),sum(r['shared'] for r in rows),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        rows=sum([read(DATA/f'output/{p}share_{i}.csv') for p in (('','additional_') if '--extra' in sys.argv else ('',)) for i in [1,2,3]],[])
        assert len(rows)==3*(len(NAMES)+len(LIMITED)+(6 if '--extra' in sys.argv else 0))
        publish(PUB,'storage',rows)
        print('shared',sum(int(r['shared']) for r in rows))
    else:run(int(sys.argv[1]),'--extra' in sys.argv)
