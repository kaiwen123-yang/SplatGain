"""Offline XFS block sharing of immutable D57 variants. Preserve the complete normal NPZ files."""
import fcntl,struct,os,json
from pathlib import Path
import numpy as np
from experiments.v3h_render import digest
from experiments.v3h_stream_report import publish

# Linux fs.h FIDEDUPERANGE. The filesystem compares bytes and shares only identical extents.
FIDEDUPERANGE=0xc0189436
STEP=16384
LENGTH=STEP*256


def share(a,b):
    if a.samefile(b):return 0
    if a.stat().st_size!=b.stat().st_size:return 0
    shared=0
    with a.open('rb') as x,b.open('r+b') as y:
        start=0
        while True:
            u=x.read(LENGTH)
            v=y.read(LENGTH)
            n=len(u)//STEP
            if n==0:break
            A=np.frombuffer(u,'u1',count=n*STEP).reshape(n,STEP)
            B=np.frombuffer(v,'u1',count=n*STEP).reshape(n,STEP)
            eq=(A==B).all(1)
            split=np.flatnonzero(np.diff(np.r_[False,eq,False])).reshape(-1,2)
            for lo,hi in split:
                off=start+int(lo)*STEP
                size=int(hi-lo)*STEP
                req=bytearray(struct.pack('=QQHHIqQQiI',off,size,1,0,0,y.fileno(),off,0,0,0))
                fcntl.ioctl(x.fileno(),FIDEDUPERANGE,req,True)
                count,status=struct.unpack('=QQHHIqQQiI',req)[7:9]
                if status or count!=size:raise OSError('range did not match')
                shared+=count
            start+=len(u)
    return shared


def run():
    cor=Path(os.environ['COR'])
    if cor.resolve()!=cor or cor.parent.name!='SplatGain-v3m':raise ValueError('unexpected workspace')
    rows=[]
    for n in (1,2,3):
        for stage in ('maps','limit'):
            base=cor/stage/str(n)
            src=base/'maps'/('dual' if stage=='maps' else 'limit_dual')/'field.npz'
            if src.resolve()!=src or not src.is_file():raise ValueError('reference field')
            def registered(path):
                meta=json.loads((base/'vis'/path.parent.name/'rendered.json').read_text())
                if meta['model']!=digest(path) or not (base/'vis'/path.parent.name/'summary.csv').exists():
                    raise ValueError('unsealed input')
                return meta['model']
            first=registered(src)
            for target in sorted((base/'maps').glob('*/field.npz')):
                if target.resolve()!=target or target==src:continue
                if not target.is_relative_to(cor) or target.stat().st_nlink!=1:raise ValueError('unexpected link')
                old=registered(target)
                shared=share(src,target)
                if old!=digest(target):raise ValueError('changed output bytes')
                rows.append(dict(fold=n,arm=target.parent.name,logical_bytes=target.stat().st_size,
                                 shared_bytes=shared,unchanged=1))
            assert first==digest(src)
            print(n,stage,len(rows),sum(r['shared_bytes'] for r in rows),flush=True)
    if len(rows)!=48:raise ValueError('expected 16 sibling variants per fold')
    publish(Path('results/v3m'),'storage',rows)


if __name__=='__main__':run()
