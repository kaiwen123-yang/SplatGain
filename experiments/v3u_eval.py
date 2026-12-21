"""Exact frozen cameras, including failures. Independent, completion-driven TUM scoring."""
from pathlib import Path
import sys,time,os
from experiments.v3p_eval import mask
from experiments.v3o_controls import metric,evaluate
from experiments.v3u_stream import DATA,JOBS,SCENES,read

def run(slot,slots):
    os.chdir(DATA)
    ref=Path(os.environ['VR'])/'run/scores'
    log=Path(os.environ['BASE'])/'log'
    done=log/'maps.exit'
    if DATA.name=='contrast' and (log/'reuse.active').is_file():
        while not (log/'reuse.exit').is_file():time.sleep(4)
        if (log/'reuse.exit').read_text().strip()!='0':raise ValueError('additional writer failed')
    net=metric()
    pending=[(s,a,k) for a,k in JOBS for s in SCENES][slot::slots]
    while pending:
        missing=[]
        for s,a,k in pending:
            path=DATA/f'maps/{s}/{a}_{k}'
            if not (path/'done.json').exists():
                missing.append((s,a,k))
                continue
            folder=DATA/f'scores/{s}/{a}_{k}'
            folder.mkdir(parents=True,exist_ok=True)
            if not (folder/'summary.csv').is_file():
                evaluate(s,a,k,path,folder,net,save_views=False)
            row,=read(folder/'summary.csv')
            other,=read(ref/s/'ddd_0/summary.csv')
            assert all(row[q]==other[q] for q in ('queries','track','gsplat','writes','planned','views','valid'))
            if not (folder/'correct.bin').exists():mask(s,path,folder)
            if a=='anchor':
                assert row['map_sha']==other['map_sha']
                assert (folder/'correct.bin').read_bytes()==(ref/s/'ddd_0/correct.bin').read_bytes()
        if missing:
            if done.exists() and any(not (DATA/f'maps/{s}/{a}_{k}/done.json').exists() for s,a,k in missing):
                raise ValueError(('producer finished with missing maps',missing))
            time.sleep(6)
        pending=missing
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
