"""Replay the same measured SG/GO queue, one scene at a time. See V3C_SERIES.md."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

from experiments.v3c_series import PLAN,layout
from experiments.v3c_score import ORDER


def execute(a,scene):
    root,track=layout(scene,a.tum,a.tracks)
    folder=a.out/scene/a.variant
    folder.mkdir(exist_ok=True,parents=True)
    def call(filename,*args,external=False,offline=False):
        opts=dict(os.environ)
        if external:
            opts['LD_LIBRARY_PATH']=a.libraries
        command=['taskset','-c',a.offline if offline else a.cores,sys.executable,'-Bu',
                 str(Path('experiments')/filename),*map(str,args)]
        subprocess.run(command,check=True,env=opts)
    options=['--root',root,'--track',track,'--install',a.install,'--libraries',a.libraries,
             '--go-dir',a.variant]
    call('v3c_duel.py',*options,'--out',folder/'warm','--mode','check','--order','sg','go')
    call('v3c_duel.py',*options,'--out',folder/'measured')
    for path in [folder/'warm/01_go',*[folder/'measured'/f'{k:02}_{m}' for k,m in enumerate(ORDER)]]:
        call('v3c_lens.py','--root',root,'--track',track,'--bridge',a.bridge,'--run',path,
             '--rgb-only',external=path.name.endswith('_go'))
    call('v3c_series.py','all','--tum',a.tum,'--tracks',a.tracks,'--folder',folder,
         '--scene',scene,'--workers',a.workers,offline=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scenes',nargs='+',choices=list(PLAN))
    for k in ('tum','tracks','install','bridge','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--libraries',required=True)
    p.add_argument('--variant',choices=('equal','reopen'),default='equal')
    p.add_argument('--cores',default='12-19')
    p.add_argument('--offline',default='52-63')
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    failed=[]
    for scene in a.scenes:
        try:
            execute(a,scene)
        except subprocess.CalledProcessError as exc:
            failed.append((scene,exc.returncode))
            print('failed',scene,exc.returncode,flush=True)
    if failed:
        raise SystemExit(str(failed))
