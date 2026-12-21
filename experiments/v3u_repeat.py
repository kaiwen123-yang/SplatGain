"""Post-hoc loss matching and paired shuffle sensitivity. The primary arms stay sealed."""
import os,sys,torch,cv2,hashlib,time,fcntl,json,gzip
import numpy as np
from pathlib import Path
from statistics import mean
from experiments import v3u_train as base
from splatgain.v3u_learn import Continuous,SEEDS
from experiments.v3u_stream import DATA,ORDER,run,read,digest
from experiments.v3u_forks import PUB,publish,signature,TRAIN
from experiments.v3q_report import quota
from experiments.v3r_report import FIELDS,DEV,pairs

B=Path(os.environ['BASE'])
ALT=(71,89,107)
PARENT={**dict(zip(ALT,SEEDS)),**{k:k for k in SEEDS}}
TAG='noregret'
MODEL=DATA.name
assert MODEL in ('matchpool','reshuffle') and DATA==B/MODEL and DATA.resolve()==DATA
POOL=MODEL=='matchpool'
def architecture(name):
    # Only this isolated worker uses the override. MLP computation is fixed at construction.
    if name!=TAG or not POOL:return Continuous(name)
    net=Continuous('pool')
    net.arm=TAG
    return net

def initialize(a,k):
    assert a==TAG
    net,parent=base.init("pool" if POOL else TAG,PARENT[k])
    net.arm=TAG
    return net,parent

def fit(lane):
    bank=torch.load(B/'run/output/batch.pt',weights_only=True,mmap=True,map_location='cpu')
    assert bank['sig']==signature()
    for k in (SEEDS if lane=='matched' else ALT):
        assert POOL or k in ALT
        assert k in PARENT
        base.train(TAG,k,bank,initializer=initialize)
        d=DATA/f'fit/{TAG}_{k}'
        r,=read(d/'receipt.csv')
        prev='pool' if POOL else TAG
        old=B/f'run/fit/{prev}_{PARENT[k]}'
        parent,=read(old/'receipt.csv')
        assert r['parent']==parent['parent'] and r['parameters']==parent['parameters']
        order=lambda p:[v['order'] for v in read(p/'steps.csv')]
        assert (order(d)==order(old))==(k in SEEDS)
        net=base.load(TAG,k,'cpu')
        assert all(v.kind==('mlp' if POOL else 'plain') for v in [*net.blocks,net.across])
        test=Continuous('pool' if POOL else TAG)
        test.arm=TAG
        test.load_state_dict(net.state_dict())
        ix=torch.where(bank['part']>=0)[0][:4]
        inputs=base.subset(bank['x'],ix)
        with torch.inference_mode():
            assert all(torch.equal(a,b) for a,b in zip(test.eval()(inputs),net(inputs)))
        publish(d,'configuration',[dict(family=MODEL,objective=TAG,parent_seed=PARENT[k],order_seed=k,
            source=digest(Path(__file__)),kind=net.across.kind,model=digest(d/'model.pt'))])
        print('verified',MODEL,k,PARENT[k],r['threshold'],r['n_D'],flush=True)

def write_one(s,k):
    folder=DATA/f'maps/{s}/{TAG}_{k}'
    if (folder/'done.json').exists():return
    with open(DATA/f'locks/{s}_{TAG}_{k}','a') as h:
        try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if folder.exists():return
        rec,=read(DATA/f'fit/{TAG}_{k}/configuration.csv')
        assert rec['family']==MODEL and rec['source']==digest(Path(__file__))
        assert rec['kind']==('mlp' if POOL else 'plain')
        while int(Path('/sys/fs/cgroup/memory.stat').read_text().split()[1])>96*1024**3:time.sleep(5)
        run(s,TAG,k)

def worker():
    # Consume the longest streams first and reserve short streams for the end of the queue.
    trials=(*SEEDS,*ALT) if POOL else ALT
    for group in (ORDER[:3],ORDER[3:]):
        for k in trials:
            for s in group:write_one(s,k)
def score():
    from experiments import v3u_eval
    trials=(*SEEDS,*ALT) if POOL else ALT
    v3u_eval.JOBS=[(TAG,k) for k in trials]
    v3u_eval.run(int(sys.argv[2]),int(sys.argv[3]))

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # Inject a model constructor into the unchanged shared training and replay code for this process.
    base.Continuous=architecture
    if sys.argv[1]=='fit':
        torch.cuda.set_per_process_memory_fraction(.095)
        fit(sys.argv[2])
    elif sys.argv[1]=='write':
        torch.cuda.set_per_process_memory_fraction(.035)
        worker()
    elif sys.argv[1]=='score':score()
