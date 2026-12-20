"""Share only byte-identical sealed baseline renders on the same server volume."""
import os
from pathlib import Path
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read
from experiments.v3j_protocol import queries
from experiments.v3l_external import SCENES


def run():
    current=Path(os.environ['BASE'])
    old=Path(os.environ['LAST'])
    if (current==old or current.resolve()!=current or old.resolve()!=old or
            current.name!='SplatGain-v3m' or old.name!='SplatGain-v3l'):raise ValueError('wrong data roots')
    files=[]
    for n in (1,2,3):
        for k in ('trace','go'):
            rel=Path(f'corridor/maps/{n}/vis/{k}')
            files.extend((rel/str(i),rel/str(i)) for i in queries(n))
    for s in SCENES:
        for k in ('trace_11','go_0','direct_0'):
            src=Path('run/scores')/s/k
            dst=src if k!='direct_0' else src.with_name('source_rule_0')
            if read(old/src/'summary.csv')[0]['map_sha']!=read(current/dst/'summary.csv')[0]['map_sha']:
                raise ValueError('different baseline')
            files.extend((src/p.name,dst/p.name) for p in (old/src).glob('*.npz'))
    count=size=unchanged=0
    for a,b in files:
        original,target=old/a,current/b
        if original.resolve()!=original or target.resolve()!=target or not target.is_file():
            raise ValueError('unexpected link or missing record')
        if target.samefile(original):continue
        before=target.stat()
        if before.st_nlink!=1 or original.stat().st_size!=before.st_size or digest(original)!=digest(target):
            unchanged+=1
            continue
        stage=target.with_name(target.name+'.verified')
        os.link(original,stage)
        if not stage.samefile(original) or before.st_mtime_ns!=target.stat().st_mtime_ns:raise ValueError('stale file')
        stage.replace(target)
        if not target.samefile(original):raise ValueError('link failure')
        count+=1
        size+=before.st_size
    print('checked',len(files),'shared',count,'bytes',size,'distinct',unchanged,flush=True)


if __name__=='__main__':run()
