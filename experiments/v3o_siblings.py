"""XFS coalescing of intervals that differ from the surface reference but recur in other siblings."""
from pathlib import Path
from contextlib import ExitStack
import os,struct,fcntl,json
from experiments.v3m_storage import FIDEDUPERANGE,STEP,LENGTH
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest

PUB=Path('results/v3o')


def apply(files,src,dst,lo,end):
    n=end-lo
    req=bytearray(struct.pack('=QQHHIqQQiI',lo,n,1,0,0,files[dst].fileno(),lo,0,0,0))
    fcntl.ioctl(files[src].fileno(),FIDEDUPERANGE,req,True)
    amount,status=struct.unpack('=QQHHIqQQiI',req)[7:9]
    if status!=0 or amount!=n:raise OSError('share refused')
    return amount


def share(group):
    size=group[0].stat().st_size
    assert len({p.stat().st_size for p in group})==1
    assert len({p.stat().st_ino for p in group})==len(group)
    total=[0]*len(group)
    with ExitStack() as stack:
        files=[stack.enter_context(p.open('r+b' if j else 'rb')) for j,p in enumerate(group)]
        for start in range(0,size,LENGTH):
            data=[f.read(LENGTH) for f in files]
            active={}
            stop=len(data[0])//STEP*STEP
            for pos in range(0,stop,STEP):
                base=data[0][pos:pos+STEP]
                parents={}
                links={}
                for j in range(1,len(data)):
                    chunk=data[j][pos:pos+STEP]
                    if chunk==base:continue
                    p=parents.setdefault(chunk,j)
                    if p!=j:links[j]=p
                for j,(p,lo) in list(active.items()):
                    if links.get(j)!=p:
                        total[j]+=apply(files,p,j,lo,start+pos)
                        del active[j]
                for j,p in links.items():active.setdefault(j,(p,start+pos))
            for j,(p,lo) in active.items():total[j]+=apply(files,p,j,lo,start+stop)
    return total


def run():
    cor=Path(os.environ['COR'])
    assert cor.resolve()==cor and cor.name=='corridor' and cor.parent.name=='SplatGain-v3o'
    old=sum([read(PUB/f'storage_{batch}.csv') for batch in ('first','second')],[])
    assert len(old)==57
    output=[]
    for fold in ('1','2','3'):
        for mode in ('maps','limit'):
            z=cor/mode/fold
            islimit=mode=='limit'
            names=[('limit_' if islimit else '')+'surface']
            names.extend(r['arm'] for r in old if r['fold']==fold and r['arm'].startswith('limit_')==islimit)
            assert len(names)==len(set(names))==(4 if islimit else 17)
            group=[z/'maps'/a/'field.npz' for a in names]
            expected=[]
            for a,p in zip(names,group,strict=True):
                assert p.resolve()==p and p.is_relative_to(z/'maps') and p.stat().st_nlink==1
                header=json.loads((z/'vis'/a/'rendered.json').read_text())
                assert str(header['fold'])==fold and header['arm']==a and digest(p)==header['model']
                expected.append(header['model'])
            bytecounts=share(group)
            for a,p,sha,amount in zip(names,group,expected,bytecounts,strict=True):
                assert digest(p)==sha
                output.append(dict(fold=fold,arm=a,secondary_shared=amount,sha=sha))
            print(fold,mode,sum(bytecounts),flush=True)
    publish(PUB,'storage_siblings',output)
    print('additional',sum(v['secondary_shared'] for v in output))


if __name__=='__main__':run()
