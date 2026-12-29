"""Post-seal feasibility across many sections sharing the same atom.

Uses answers on explicitly declared development images only. All hypothetical
peak vectors are discarded. These arrays must never be used as mapping features.
"""
import sys
import os
import numpy as np
import torch
from experiments.v7_capacity import extract,gradient,fields,ROOT,inputs,BANK,frames,preload,SCENES,run,save,read
from experiments.v7_envelope import intensity,hits
from experiments.v5_summary import verify_group
from experiments.v7_trace import test
from splatgain.v3z_edges import valid

STAGE="joint_bounds"
TRIALS=("initial","shared","old","appended","even","odd","permuted")


def load(ix):
    with np.load(ix)as q:
        return q["ix"],q["ref"]


def bundle(s,probes,g):
    from experiments.v3w_quality import planes
    import gsplat
    cloud=planes(torch.as_tensor(g,device="cuda"))
    table=[]
    for i,camera,*_ in probes:
        p=ROOT/"trace"/s/f"{i}_3.npz"
        if not p.is_file():
            continue
        ix,ref=load(p)
        if not len(ix):
            continue
        K=torch.tensor(camera.K,device="cuda",dtype=torch.float)
        K[:2,2]+=.5
        V=K.new_tensor(np.linalg.inv(camera.pose))
        h,w=camera.depth.shape
        _,_,raw=gsplat.rasterization(*cloud[:5],V[None],K[None],w,h,packed=False,eps2d=.09,
                                    near_plane=.05,render_mode="RGB+ED")
        meta={k:t.cpu().numpy()if torch.is_tensor(t)else t for k,t in raw.items()
              if k in ("tile_size","width","isect_offsets","flatten_ids","means2d","conics","depths")}
        for lo in range(0,len(ix),128):
            addr,kernel,z=extract(meta,g,ix[lo:lo+128])
            table.append((i,addr,kernel,z,ref[lo:lo+128]))
    return table


def solve(g,table,ids,enabled):
    initial=np.rint(g[:,10]*255.).astype("u1")
    if not ids:
        return initial,0
    active=[q for q in table if q[0]in ids]
    if not active:
        return initial,0
    # Preserve a single physical variable even across nonadjacent views.
    changed=np.unique(np.concatenate([q[1][q[2]>0]for q in active]))
    changed=changed[enabled[changed]]
    old=initial.astype("d")/255.
    inputs=[]
    for _,index,kernel,z,ref in active:
        inputs.append((index,kernel*old[index],z,ref))
    ones=np.ones_like(old)
    agreement=np.zeros(len(g))
    total=np.zeros(len(g))
    def quality(choice):
        correct=0;valid_count=0;centres=0
        weight=np.divide(choice,initial,out=np.ones(len(g)),where=initial>0)
        for index,mass,z,ref in inputs:
            d,a=intensity(weight[index]*mass,z)
            correct+=int(hits(d,a,ref,.0001).sum())
            valid_count+=int((a>=.5).sum())
            centres+=int(((a[:,1]>=.5)&(np.abs(d[:,1]-ref[:,1])<=.1)).sum())
        return correct,centres,valid_count,-int((initial!=choice).sum())
    for idx,mass,z,ref in inputs:
        agree=(np.abs(z-ref[...,None])<.07)*mass
        agreement+=np.bincount(idx.ravel(),weights=agree.ravel(),minlength=len(g))
        total+=np.bincount(idx.ravel(),weights=mass.ravel(),minlength=len(g))
    best=initial.copy()
    rank=quality(best)
    if not len(changed):
        return best,rank[0]
    for start in (.02+.98*agreement/np.maximum(total,1.e-7),ones):
        r=ones.copy()
        r[changed]=start[changed]
        p=np.zeros(len(changed))
        v=p.copy()
        for j in range(97):
            if j%4==0:
                proposal=np.rint(initial*r).astype("u1")
                score=quality(proposal)
                if score>rank:
                    rank=score
                    best=proposal
            if j==96:
                break
            derivative=np.zeros(len(g))
            for index,mass,z,ref in inputs:
                derivative+=gradient(r,index,mass,z,ref)
            grad=derivative[changed]
            p=.9*p+.1*grad
            v=.99*v+.01*grad**2
            lr=(.103 if j<56 else .035)*(1.-.99**(j+1))**.5/(1.-.9**(j+1))
            r[changed]=np.clip(r[changed]-lr*p/(np.sqrt(v)+1.e-7),0.,1.)
    assert (best<=initial).all()and (best[~enabled]==initial[~enabled]).all()
    return best,rank[0]


def evaluate(s,probes,g,old,arm):
    from experiments.eth_maps import draw,planes
    system=bundle(s,probes,g)
    indexes=sorted(set(t[0]for t in system))
    assert not set(indexes[::2])&set(indexes[1::2])
    sides={i:j%2 for j,i in enumerate(indexes)}
    enabled=np.ones(len(g),bool)
    original=np.rint(g[:,10]*255.).astype("u1")
    answers={}
    rows=[]
    baseline={}
    for name in TRIALS:
        choose=[]if name in ("initial","permuted")else indexes[0::2]if name=="even"else indexes[1::2]if name=="odd"else indexes
        allowed=np.arange(len(g))<old if name=="old"else np.arange(len(g))>=old if name=="appended"else enabled
        selected,bound=solve(g,system,choose,allowed)
        if name=="shared":
            answers["shared"]=selected
        if name=="permuted":
            best=answers["shared"]
            selected=best.copy()
            # Reassign reductions within original peak byte and address range.
            groups=original.astype(int)+256*(np.arange(len(g))>=old)
            for key in np.unique(groups):
                idx=np.flatnonzero(groups==key)
                if len(idx)>1:
                    selected[idx]=np.roll(best[idx],len(idx)//2)
            assert np.array_equal(np.bincount(best,minlength=256),np.bincount(selected,minlength=256))
        simulated=g.copy()
        simulated[:,10]=selected.astype("f")/255.
        cloud=planes(torch.tensor(simulated,device="cuda"))
        for i,q,*_ in probes:
            raw,z=draw(cloud,q.pose,q.K,q.depth.shape)
            ok=valid(q.depth)
            good=ok&(z>0)&(abs(z.astype("d")-q.depth)<=.1)
            if name=="initial":
                baseline[i]=good
            item=dict(scene=s,view=i,arm=arm,case=name,role="fitted"if i in choose else "other",
               edits=int(np.count_nonzero(selected!=original)),replay=int(bound),
               valid=int(ok.sum()),ok10=int(good.sum()),miss=int(((z<=0)&ok).sum()),
               gained=int((good&~baseline[i]).sum()),harmed=int((baseline[i]&~good).sum()))
            for r in (3,7):
                p=ROOT/"trace"/s/f"{i}_{r}.npz"
                n=correct=center=0
                if p.is_file():
                    indices,ref=load(p)
                    pred=z.ravel()[indices].astype("d")
                    n=len(ref)
                    correct=int(test(pred,ref)[1].sum())
                    center=int((valid(pred[:,1])&(abs(pred[:,1]-ref[:,1])<=.10)).sum())
                item.update({f"n{r}":n,f"hit{r}":correct,f"center{r}":center})
            rows.append(item)
        print(s,arm,name,len(choose),int((selected!=original).sum()),bound,flush=True)
    return rows


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        preload()
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.074)
        scene=sys.argv[1]
        assert scene in SCENES
        probes=list(frames(scene))
        old=len(inputs(BANK/scene)[-1])
        results=[]
        for arm,g in fields(scene):
            results.extend(evaluate(scene,probes,g,old,arm))
        save(STAGE+"_"+scene,results)
    else:
        verify_group(ROOT,"capacity",4)
        tasks={s:(set(),"v7_shared_capacity",[s],[f"results/{STAGE}_{s}.csv"])for s in SCENES}
        run(STAGE,tasks,3)
        save(STAGE,[r for s in SCENES for r in read(ROOT/f"results/{STAGE}_{s}.csv")])
