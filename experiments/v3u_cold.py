"""Same random tensors for the pooled and attention networks. Run with DATA=BASE/cold."""
from pathlib import Path
import cv2,torch,hashlib,os,sys,gzip,fcntl,time
from statistics import mean
from experiments.v3u_train import train,checksum,Continuous,read,publish,DATA,SEEDS,PUB,signature,digest
from experiments.v3u_stream import ORDER,run
from experiments.v3r_report import DEV,TRAIN,FIELDS
import numpy as np

B=Path(os.environ['BASE'])
assert DATA==B/'cold' and DATA.resolve()==DATA and (DATA/'prefix').samefile(B/'run/prefix')
ARMS=('joint','pool')
def fresh(arm,k):
    torch.manual_seed(k)
    net=Continuous(arm)
    h=hashlib.sha256()
    for name,v in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return net.cuda(),h.hexdigest()
def fit(arm):
    pack=torch.load(B/'run/output/batch.pt',map_location='cpu',mmap=True,weights_only=True)
    assert pack['sig']==signature() and arm in ARMS
    torch.cuda.set_per_process_memory_fraction(.095)
    for seed in SEEDS:train(arm,seed,pack,initializer=fresh)

def collect():
    models=[];rows=[];curves=PUB/'cold_curves'
    curves.mkdir(exist_ok=True)
    for k in SEEDS:
        parents=set()
        orders=[]
        for a in ARMS:
            d=DATA/f'fit/{a}_{k}'
            r,=read(d/'receipt.csv')
            assert r['source']==checksum() and digest(d/'model.pt')==r['model'] and digest(d/'steps.csv')==r['trace']
            assert int(r['parameters'])==43572245 and int(r['steps'])==864
            order=[q['order'] for q in read(d/'steps.csv')]
            w=B/f'run/fit/{a}_{k}'
            assert order==[q['order'] for q in read(w/'steps.csv')]
            orders.append(order)
            parents.add(r['parent'])
            models.append(r)
            (curves/f'{a}_{k}.csv.gz').write_bytes(gzip.compress((d/'steps.csv').read_bytes(),mtime=0))
            for s in ORDER:
                v,=read(DATA/f'scores/{s}/{a}_{k}/summary.csv')
                old,=read(B/f'run/scores/{s}/anchor_0/summary.csv')
                assert all(v[t]==old[t] for t in ('track','queries','valid','planned','missing','views','writes','gsplat'))
                src=DATA/f'maps/{s}/{a}_{k}'
                m,=read(src/'sealed.csv')
                assert m['output_sha']==v['map_sha'] and m['model']==r['model'] and m['policy']==checksum()
                from experiments.v3q_report import quota
                with np.load(src/'edit.npz') as z:quota(a,z['actions'],z['kept'],read(src/'events.csv'))
                plain=np.fromfile(Path(os.environ['VR'])/f'run/scores/{s}/plain_0/correct.bin',dtype='u1')
                mask=np.fromfile(DATA/f'scores/{s}/{a}_{k}/correct.bin',dtype='u1')
                assert mask.shape==plain.shape
                say=np.array([t.bit_count() for t in range(256)])
                pct=lambda q:100*int(say[q].sum())/int(v['valid'])
                assert abs(pct(mask)-float(v['ok10_pct']))<1.e-7
                rows.append(dict(arm=a,seed=k,scene=s,field=v['map_sha'],views=v['views'],
                          **{f:float(v[f]) for f in FIELDS[:-2]},fix_pp=pct(mask&~plain),harm_pp=pct(plain&~mask)))
        assert len(parents)==1 and orders[0]==orders[1]
    results=[]
    for split,sites in [('dev',DEV),('training',TRAIN)]:
        for a in ARMS:
            q=[v for v in rows if v['arm']==a and v['scene'] in sites]
            results.append(dict(split=split,arm=a,**{k:mean(t[k] for t in q) for k in FIELDS}))
    for v in results:print(v)
    publish(PUB,'cold_models',models)
    publish(PUB,'cold_tum',rows)
    publish(PUB,'cold_macro',results)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='fit':fit(sys.argv[2])
    elif sys.argv[1]=='check':collect()
    elif sys.argv[1]=='write':
        torch.cuda.set_per_process_memory_fraction(.035)
        for seed in SEEDS:
            for arm in ARMS:
                for s in ORDER:
                    if (DATA/f'maps/{s}/{arm}_{seed}/done.json').exists():continue
                    with (DATA/f'locks/{s}_{arm}_{seed}').open('a') as handle:
                        try:fcntl.flock(handle,fcntl.LOCK_NB|fcntl.LOCK_EX)
                        except BlockingIOError:continue
                        while Path('/sys/fs/cgroup/memory.stat').exists() and int(Path('/sys/fs/cgroup/memory.stat').read_text().split()[1])>94*1024**3:time.sleep(8)
                        if not (DATA/f'maps/{s}/{arm}_{seed}/done.json').exists():run(s,arm,seed)
    elif sys.argv[1]=='score':
        from experiments import v3u_eval as score
        score.JOBS=[(a,k) for k in SEEDS for a in ARMS]
        score.run(0,1)
