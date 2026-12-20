"""Keep deployed maps byte-for-byte while sharing verified XFS extents inside each fold."""
from pathlib import Path
import os,json,sys
from experiments.v3m_storage import share
from experiments.v3h_render import digest
from experiments.v3h_stream_report import publish,read


def run(phase):
    cor=Path(os.environ['COR'])
    if cor.resolve()!=cor or cor.parent.name!='SplatGain-v3o':raise ValueError('unexpected directory')
    rows=[]
    for n in (1,2,3):
        source='decisions' if phase=='first' else 'dense_decisions'
        keys=[v['arm'] for v in read(cor/f'maps/{n}/{source}.csv')]
        for part in (['maps','limit'] if phase=='first' else ['maps']):
            prefix='limit_' if part=='limit' else ''
            root=cor/part/str(n)
            base=root/'maps'/(prefix+'surface')/'field.npz'
            if not base.is_file() or base.resolve()!=base:raise ValueError('unverified base')
            initial=digest(base)
            for arm in keys:
                target=root/'maps'/(prefix+arm)/'field.npz'
                if target==base or not target.is_file():continue
                receipt=json.loads((target.parent/'done.json').read_text())
                if (target.resolve()!=target or not target.is_relative_to(cor) or target.stat().st_nlink!=1
                        or receipt['version']!=prefix+arm or receipt['fold']!=n):raise ValueError('unexpected file')
                sha=digest(target)
                count=share(base,target)
                if digest(target)!=sha:raise ValueError('byte verification')
                rows.append(dict(fold=n,arm=prefix+arm,logical=target.stat().st_size,shared=count,sha=sha))
            assert initial==digest(base)
            print(n,part,len(rows),sum(r['shared'] for r in rows),flush=True)
    assert len(rows)==(51 if phase=='first' else 6)
    publish(Path('results/v3o'),'storage_'+phase,rows)


if __name__=='__main__':run(sys.argv[1])
