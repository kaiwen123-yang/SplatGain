"""Audit every physical branch and partition by stream and role before training."""
import torch,os
from experiments.v3u_forks import (PUB,SPEC,DATA,BANK,signature,charge,NAMES,read,
    publish,FOLLOW,H,SCENES,TRAIN)

PACK=DATA/'output/batch.pt'
def load_one(r,sig):
    s,i=r['scene'],int(r['index'])
    obj=torch.load(BANK/f'{s}/{i}.pt',weights_only=True,map_location='cpu')
    assert obj['sig']==sig and obj['prefix']==r['state']
    assert r['role']=='diagnostic' or s in TRAIN
    assert all(v.isfinite().all() for v in obj['inputs'].values())
    p,k=obj['plan'],obj['keep']
    assert ((k==p)|(k<0)).all()
    assert all(charge(v)==64 for v in p) and all(charge(v)==48 for v in k)
    assert len(torch.unique(k,dim=0))==obj['unique']
    assert (obj['labels'][:,0,:,:,:3]==0).all()
    return obj

def build():
    torch.set_num_threads(1)
    sig=signature()
    rows=read(SPEC)
    assert len(rows)==344 and len({(r['scene'],r['index']) for r in rows})==344
    xs=[];labels=[];parts=[];raw=[];edits=[];diag=[]
    for r in rows:
        s,i=r['scene'],int(r['index'])
        o=load_one(r,sig)
        part=list(TRAIN).index(s) if r['role']=='fit' else -1
        parts.append(part)
        xs.append(o['inputs'])
        labels.append(o['labels'][:2].float())
        modes=FOLLOW if part>=0 else (*FOLLOW,'direct','random')
        if part<0:diag.append(o['labels'].float())
        assert len(modes)==len(o['trace'])
        for j,name in enumerate(NAMES):
            key=dict(scene=s,index=i,role=r['role'],choice=name,allowed=int(o['inputs']['eligible'][j]))
            a=o['audit'][j].tolist()
            edits.append(dict(**key,**dict(zip(('undo','reassign','risk','protect','owner','fixed','harmed','changes','retained_changes','switch'),a,strict=True)),
                          unique=o['unique'],overlap_pairs=int((o['inputs']['overlap']>0).sum()),
                          supported=int((o['inputs']['impact'].sum(1)>0).sum())))
            for m,mode in enumerate(modes):
                t=o['trace'][m,j]
                assert (mode not in ('isolated','direct')) or not (t[[0,3]]!=0).any()
                for h,v in zip(H,o['labels'][m,j],strict=True):
                    valid=int(v[:,3].sum())
                    assert valid>0
                    fixed,harmed=v[:,:2].sum(0).long().tolist()
                    raw.append(dict(**key,follow=mode,h=h,valid=valid,edge=int(v[0,3]),fixed=fixed,harmed=harmed,
                        efix=int(v[0,0]),eharm=int(v[0,1]),net=fixed-harmed,loss_gain_m=float(v[:,2].sum()),
                        first=int(t[0]),second=int(t[3]) if h==7 else -1,
                        shared_writes=int(t[1])+(int(t[4]) if h==7 else 0),
                        owner_changes=int(t[2])+(int(t[5]) if h==7 else 0),
                        migrated_at_6=int(t[6]) if h==7 else -1))
    assert len(raw)==12800 and len(edits)==2752
    assert [parts.count(i) for i in (-1,0,1,2)]==[56,96,96,96]
    data={k:torch.stack([x[k] for x in xs]) for k in xs[0]}
    assert data['eligible'][:,0].all()
    out=dict(x=data,y=torch.stack(labels),diag=torch.stack(diag),part=torch.tensor(parts),sig=sig)
    torch.save(out,PACK.with_suffix('.partial'))
    os.replace(PACK.with_suffix('.partial'),PACK)
    publish(PUB,'branches',raw)
    publish(PUB,'edits',edits)
    print('prefixes',len(rows),'training',sum(t>=0 for t in parts),'outcomes',len(raw),'distinct retained per prefix',sum(r['unique'] for r in edits[::8]))
if __name__=='__main__':
    import time
    gate=DATA.parent/'log/causal.exit'
    if (DATA.parent/'log/recheck_clock').exists():
        while not gate.is_file():time.sleep(5)
        assert gate.read_text().strip()=='0'
    build()
