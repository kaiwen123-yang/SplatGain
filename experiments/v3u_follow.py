"""Additional diagnostic: freeze the first allocation, run the learned v3u follower instead of v3t."""
import cv2,torch,sys
from experiments.v3u_forks import (DATA,PUB,BANK,read,publish,signature,SPEC,SCENES,TRAIN,
    sequence,SeedMap,Ledger,Origins,append,packet,cached,apply,commit_sources,fork_memory,packed,visibility,
    panel,settle,render_dense,region_delta,camera)
from experiments.v3u_stream import load,decide,proposals,NAMES
from experiments.v3u_diagnostic import reduction
H=(5,7,11,15)

def forward(state,p,out,l,b,later,net):
    now=apply(state,p.x,out)
    ledger,book=fork_memory(l,b)
    commit_sources(ledger,book,p.x,out)
    witness=camera(later[0][1],out['delta'])
    end=max(h for h in H if h<=len(later))
    evidence={}
    decisions=[]
    for h,(i,frame) in enumerate(later,1):
        if h==end:
            evidence[h]=(render_dense(now,frame),tuple(decisions))
            break
        if h%2:
            now=append(now,ledger,book,i,witness)
            continue
        before=now
        now=append(now,ledger,book,i,frame)
        if h==end-1:continue
        mid,next_=later[h][1],later[h+1][1]
        u,w,g=packet(before,now,ledger,book,frame,witness,mid)
        # Evaluate h+1 first, when it is a readout. Only then consume it for the next proposal.
        if h+1 in H:
            evidence[h+1]=(render_dense(now,mid),tuple(decisions))
        plan,par,j,_,_,_,d,_=decide(u,net,frame,mid,w,g,'joint')
        _,edit,*_=settle(now,u,g,plan,par,d,mid,next_,True)
        now=apply(now,u.x,edit)
        commit_sources(ledger,book,u.x,edit)
        witness=camera(mid,edit['delta'])
        decisions.append(j)
    return evidence

@torch.inference_mode()
def run(s):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.04)
    nets={a:load(a,11) for a in ('joint','pool')}
    rows={int(r['index']):r for r in read(SPEC) if r['role']=='diagnostic' and r['scene']==s}
    claims={(int(r['index']),r['arm']):r['choice'] for r in read(PUB/'diagnostic.csv') if r['scene']==s and r['seed']=='11'}
    assert len(rows)==8
    stamp,seq=sequence(s)
    state=SeedMap(max_additions=3072)
    l,b=Ledger(),Origins()
    output=[]
    sig=signature()
    for t,(i,fr) in enumerate(seq.items()):
        state=append(state,l,b,i,fr)
        if i not in rows:continue
        assert stamp==rows[i]['track'] and state.fingerprint==rows[i]['state']
        later=list(seq.items())[t+1:t+16]
        x=torch.load(DATA/f'prefix/{s}/{i}.pt',map_location='cpu',weights_only=True)
        o=torch.load(BANK/f'{s}/{i}.pt',map_location='cpu',weights_only=True)
        assert o['sig']==sig and o['prefix']==rows[i]['state']
        p=cached(s,i,x)
        mid,end=later[0][1],later[1][1]
        field=packed(state.field)
        w=visibility(field,p.x['ids'].numpy(),mid)
        g=panel(field,p,mid,w)
        arg=proposals(p,fr,mid,w,g)
        (plans,allowed),pars,*_=arg
        assert torch.equal(plans,o['plan'])
        choices={'ddd':0}
        for a,net in nets.items():
            j=decide(p,net,fr,mid,w,g,a,shared=arg)[2]
            assert NAMES[j]==claims[i,a]
            choices[a]=j
        choices['no_undo']=choices['joint']
        runs={}
        memo={}
        for a,j in choices.items():
            keep,out,*_=settle(state,p,g,plans[j],pars[j],plans[0],mid,end,a!='no_undo')
            if a!='no_undo':assert torch.equal(keep,o['keep'][j])
            key=keep.numpy().tobytes()
            if key not in memo:memo[key]=forward(state,p,out,l,b,later,nets['joint'])
            runs[a]=memo[key]
        for a in ('joint','pool','no_undo'):
            for h,(truth,trace) in runs['ddd'].items():
                other,acts=runs[a][h]
                delta=region_delta(truth,other)
                valid=int(delta[:,3].sum())
                fixed,harm=delta[:,:2].sum(0).tolist()
                ref=''
                if a!='no_undo' and h in (5,7):
                    target=o['labels'][0,choices[a],(h-5)//2]
                    assert valid==int(target[:,3].sum())
                    ref=100*float((target[:,0]-target[:,1]).sum())/valid
                assert len(acts)==len(trace)==(h-3)//2
                output.append(dict(scene=s,index=i,split='training' if s in TRAIN else 'dev',seed=11,
                    arm=a,choice=NAMES[choices[a]],h=h,valid=valid,corrected=int(fixed),harmed=int(harm),
                    gain_pp=100*(fixed-harm)/valid,active=sum(j!=0 for j in acts),
                    follow_differences=sum(j!=q for j,q in zip(trace,acts)),prior_gain_pp=ref))
        print(s,i,len(memo),len(output),flush=True)
    publish(DATA/'output','endogenous_'+s,output)

def collect():
    rows=sum([read(DATA/'output'/f'endogenous_{s}.csv') for s in SCENES],[])
    assert len([r for r in rows if int(r['h'])==7])==56*3
    for v in rows:
        for k in ('gain_pp','active','follow_differences'):v[k]=float(v[k])
    groups=reduction(rows,('split','arm','h'),('gain_pp','active','follow_differences'))
    for g in groups:
        d=[r for r in rows if all(r[k]==g[k] for k in ('split','arm','h'))]
        g['prior_gain_pp']=sum(float(t['prior_gain_pp']) for t in d)/len(d) if d[0]['prior_gain_pp'] else ''
        g['wins']=sum(t['gain_pp']>0 for t in d)
        g['losses']=sum(t['gain_pp']<0 for t in d)
        if g['split']=='dev' and g['arm']=='joint':print(g)
    publish(PUB,'endogenous',rows)
    publish(PUB,'endogenous_summary',groups)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
