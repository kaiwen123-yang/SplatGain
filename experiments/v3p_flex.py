"""Supplementary fixed-total allocation and a spatial check disjoint from proposal stencils."""
from pathlib import Path
from hashlib import sha256
import os,sys,time,json,fcntl,tempfile
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch,cv2
from experiments.v3p_protocol import DATA,sequence,TRAIN,SCENES,features,SeedMap,Ledger,Origins,ingest,record,digest
from experiments.v3p_act import decide,review,apply,commit_sources,observe,exposed
from experiments.v3p_stream import SEEDS,ORDER,stats,model,save,checkpoint
from experiments.v3p_board import image
from splatgain.v3_learn_data import packed,project,visibility
from splatgain.v3o_pose import design
from splatgain.v3p_rays import G,K,BIRTH,packet,camera
from splatgain.v3p_solve import realize

NAMES=('adaptive','flexmlp','flexdirect','freebirth','guard')
PARENTS=dict(zip(NAMES,('coupled','mlp','direct','coupled','coupled')))
JOBS=[(a,k) for k in SEEDS for a in NAMES if a!='flexdirect']+[('flexdirect',0)]
FLEX=('adaptive','flexmlp','flexdirect','freebirth')


def choose(score,legal):
    # Enumerate every feasible number of splits, then solve the two-class assignment exactly.
    q=np.where(legal.numpy(),score.numpy().astype('d'),-1.e10)
    arg=np.stack([q[:,:BIRTH].argmax(1),q[:,BIRTH:].argmax(1)+BIRTH])
    best=-np.inf
    result=None
    for n in range(0,22,2):
        ids=np.repeat([0,1],[(64-3*n)//2,n])
        actions=arg[ids]
        rank=q[np.arange(G)[None],actions]
        x,j=linear_sum_assignment(rank,maximize=True)
        if rank[x,j].min()<=-1.e9:continue
        value=rank[x,j].sum()
        if value>best:
            best=value
            result=torch.full((G,),-1,dtype=torch.long)
            result[j]=torch.as_tensor(actions[x,j])
    if result is None:raise ValueError('no offer')
    return result


def retain(plan,metric):
    best=-np.inf
    result=None
    a=torch.where((plan>=0)&(plan<BIRTH))[0]
    b=torch.where(plan>=BIRTH)[0]
    a=a[metric[a].argsort(descending=True,stable=True)]
    b=b[metric[b].argsort(descending=True,stable=True)]
    for n in range(0,17,2):
        m=(48-3*n)//2
        if n>len(b) or m>len(a):continue
        chosen=torch.cat([a[:m],b[:n]])
        q=float(metric[chosen].sum())
        if q>best:
            best=q
            result=torch.full_like(plan,-1)
            result[chosen]=plan[chosen]
    if result is None:raise ValueError('no feasible retention')
    return result


def held(field,p,fr):
    # Compare the proposed motion on other rays of the same sensor, not a future query.
    uv,z=project(field,fr)
    h,w=fr.size
    assert (h,w)==(120,160)
    allowed=np.ones((h,w),bool)
    x,y=np.floor(uv[p.x['ids'].numpy()]).astype('i8').T
    for dx in (-2,-1,0,1,2):
        for dy in (-2,-1,0,1,2):
            allowed[(y+dy).clip(0,h-1),(x+dx).clip(0,w-1)]=False
    keep=np.flatnonzero((z>.30)&(z<8.)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2))
    xx,yy=uv[keep].astype(int).T
    keep=keep[allowed[yy,xx]]
    if len(keep)<16:return None
    cell=uv[keep].astype(int)//5
    _,ii=np.unique(cell[:,1]*32+cell[:,0],return_index=True)
    use=keep[ii]
    v=visibility(field,use,fr)
    im=image(field,fr,uv[use],v)
    A,r,pix=design(v,im)
    eligible=allowed[pix[:,1],pix[:,0]]
    A,r,pix=A[eligible],r[eligible],pix[eligible]
    side=(pix[:,0]>=80).astype('i4')+2*(pix[:,1]>=60)
    if len(r)<32 or np.bincount(side,minlength=4).min()<6:return None
    return A,r,side


def admit(test,delta):
    if test is None:return False
    A,r,side=test
    y=r-A@delta
    gain=np.sqrt(r*r+.015**2)-np.sqrt(y*y+.015**2)
    avg=[gain[side==j].mean() for j in range(4)]
    return bool(sum(v>0 for v in avg)>=3 and np.mean(avg)>.000025)


def action(p,arm,net):
    decision,par,score=decide(p,net)
    if arm in FLEX:decision=choose(score,p.inputs['legal'])
    return decision,par


def accepted(p,arm,net,plan,obs):
    if arm not in FLEX:return review(p,net,plan,obs)[0]
    value=(obs[:,0]-obs[:,1]).asinh()
    if net is not None:
        y=net({k:v.cuda() for k,v in p.inputs.items()},exposed(plan,obs).cuda())[0].cpu()
        value=value+.35*y[torch.arange(G),plan.clamp_min(0)]
    return retain(plan,value)


def fit(p,arm,decision,par,test,tail=False):
    out=realize(p,decision,par,tail)
    if arm!='freebirth' and not tail and not admit(test,out['delta']):
        out=realize(p,decision,par,True)
    return out


@torch.inference_mode()
def run(s,a,k):
    net,sha=model(PARENTS[a],k)
    target=DATA/f'maps/{s}/{a}_{k}'
    assert not target.exists()
    temp=Path(tempfile.mkdtemp(dir=target.parent,prefix=target.name+'.'))
    track,seq=sequence(s)
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    clock=list(seq)
    log=[];line=[];ids=[];pre=[];post=[]
    for pos in range(0,len(clock)):
        if pos>0 and pos%2==0:continue
        i=clock[pos]
        current=seq[i]
        before=state
        state=ingest(before,current)
        record(ledger,before,state)
        book.record(before,state,i)
        if not pos:
            prev=current
            continue
        mid=seq[clock[pos+1]] if pos+1<len(clock) else None
        nxt=seq[clock[pos+2]] if pos+2<len(clock) else None
        tail=nxt is None
        p=packet(state,features(ledger,book,before,state,current,prev),mid)
        if tail:p.inputs['allow'].zero_()
        guard=None if tail or a=='freebirth' else held(packed(state.field),p,mid)
        plan,par=action(p,a,net)
        stage=fit(p,a,plan,par,guard,tail)
        live=apply(state,p.x,stage)
        if tail:
            obs=torch.zeros(G,2)
            keep=plan;out=stage
        else:
            obs=observe(state,live,p.x,camera(mid,stage['delta']),nxt)
            keep=accepted(p,a,net,plan,obs)
            out=fit(p,a,keep,par,guard)
        new=apply(state,p.x,out)
        rec=stats(plan,keep,stage,out,obs,tail)
        commit_sources(ledger,book,p.x,out)
        for j,parent in enumerate(out['parents'].numpy(),start=len(state.counts)):
            line.append((i,j,int(parent),int(book.last[parent])))
        assert len(book.born)==len(new.counts)
        ids.append(i)
        pre.append(stage['pose'].numpy());post.append(out['pose'].numpy())
        log.append(dict(index=i,**rec,held_rays=len(guard[1]) if guard is not None else 0,
                source=sha256(p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest(),
                offer=sha256(plan.numpy().tobytes()).hexdigest(),accepted=sha256(keep.numpy().tobytes()).hexdigest()))
        state=new
        if mid is not None:
            prev=camera(mid,out['delta'])
            state=ingest(new,prev)
            record(ledger,new,state)
            book.record(new,state,clock[pos+1])
    assert state.frames==len(clock) and len(log)==len(clock)//2 and sum(q['tail'] for q in log)==1
    assert len(line)==sum(v['new'] for v in log)
    checkpoint(temp/'map.npz',state)
    save(temp/'events.csv',log)
    np.savez(temp/'lineage.npz',child=np.asarray(line,dtype='i8').reshape(-1,4))
    np.savez(temp/'motion.npz',ids=ids,stage=pre,final=post)
    meta=dict(scene=s,arm=a,seed=k,model=sha,track_sha=track,output_sha=state.fingerprint,
          writes=state.frames,points=len(state.counts),writer=digest(Path(__file__)),events=digest(temp/'events.csv'),
          lineage=digest(temp/'lineage.npz'),poses=digest(temp/'motion.npz'))
    save(temp/'sealed.csv',[meta])
    (temp/'done.json').write_text(json.dumps(meta))
    temp.rename(target)
    print('checked',s,a,k,len(line),sum(t['shifted'] for t in log),flush=True)


def worker():
    torch.cuda.set_per_process_memory_fraction(.031)
    for a,k in JOBS:
        for s in ORDER:
            d=DATA/f'maps/{s}/{a}_{k}'
            if (d/'done.json').exists():continue
            with open(DATA/f'locks/{s}_{a}_{k}','a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if not d.exists():run(s,a,k)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='map':worker()
    elif sys.argv[1]=='score':
        from experiments import v3p_eval as E
        E.REF=[]
        E.GRID=JOBS
        E.run(int(sys.argv[2]),4)
    else:run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
