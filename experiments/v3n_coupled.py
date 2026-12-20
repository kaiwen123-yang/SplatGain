"""Paired edits compete with a shared pose and conditional plane increments at review time."""
import numpy as np
import torch
from splatgain.v3n_profile import linearize,translate,camera
from splatgain.v3n_joint import materialize,REVERT
from splatgain.v3_learn_data import packed,project,visibility
from experiments.v3h_learn_pair_render import image
from experiments.v3m_labels import measure
from experiments.v3m_stream import ingest,record,change,review
from experiments.v3n_labels import intervene

VARIANTS={'coupled':'joint','coupledmlp':'mlp','coupledopt':'analytic','planeonly':'joint','poseonly':'joint'}
EXTRA=[('coupledopt',0)]+[(a,k) for k in (11,29,47) for a in VARIANTS if a!='coupledopt']


def profile(x,v,control,live,table,choice,mode):
    _,kinds=materialize(table,choice)
    allow=(kinds.view(-1,2)>0).all(1).numpy()
    if mode=='poseonly':allow[:]=False
    return linearize(x,v,control,live,allow,pose=mode!='planeonly')


def refine(P,m,table,choice,change):
    active=choice.numpy()>=0
    merit=(change[:,0]-change[:,1]).numpy()
    picked=P.select(active,merit,REVERT)
    keep=choice.clone()
    keep[~torch.from_numpy(picked)]=-1
    step,displacement=P.bounded(picked)
    moved=translate(table,m,displacement,keep)
    baseline=P.bounded(np.zeros_like(picked))[0]
    naive=np.flatnonzero(active)[np.argsort(merit[active],kind='stable')[:REVERT]]
    return keep,step,moved,dict(shift_mm=1000*np.linalg.norm(step[:3]),
             turn_deg=np.rad2deg(np.linalg.norm(step[3:])),plane_mm=1000*np.abs(displacement).sum()/max(1,picked.sum()),
             pose_response_mm=1000*np.linalg.norm(step[:3]-baseline[:3]),
             reranked=int(picked[naive].sum()),moved=int((np.abs(displacement)>1e-7).sum()))


def joint_settle(arm,ledger,book,pending,middle,now,late=None):
    state,x,proposals,choice,prior,live,event=pending
    i,fr=middle
    p=packed(state.field)
    uv=project(p,fr)[0][x['ids'].numpy()]
    v=visibility(p,x['ids'].numpy(),fr)
    A=image(p,fr,uv,v)
    B=image(packed(live.field),fr,uv,v)
    P,m=profile(x,v,A,B,proposals,choice,arm)
    mask=(choice>=0).numpy()
    # Counterfactual camera update on both branches before timestamp t+2.
    nominal=camera(fr,P.bounded(np.zeros_like(mask))[0])
    hypothetical=camera(fr,P.bounded(mask)[0])
    depth=change(measure(A,v),measure(B,v))
    subsequent=review(ingest(state,nominal),ingest(live,hypothetical),x['ids'],now)
    effect=(depth+subsequent).view(102,2,2).sum(1)
    if late is not None:
        from splatgain.v3n_review import revise
        old=refine(P,m,proposals,choice,effect)[0]
        effect=revise(*late,choice,effect)
    keep,delta,updated,stats=refine(P,m,proposals,choice,effect)
    if late is not None:event['review_changed']=int(((old>=0)&(keep<0)).sum())
    committed=intervene(state,x,updated,keep,prior)
    _,codes=materialize(updated,keep)
    ids=x['ids'][codes==0]
    ledger.active[ids]=False
    book.remove(ids.numpy())
    view=camera(fr,delta)
    result=ingest(committed,view)
    record(ledger,committed,result)
    book.record(committed,result,i)
    ok=keep>=0
    removed=(choice>=0)&~ok
    utility=effect[:,0]-effect[:,1]
    event.update(reviews=64,rollback=2*int(removed.sum()),retained=2*int(ok.sum()),replayed=1,
                 removed=len(ids),shared_fit=int((keep==16).sum()),unsupported=int(((choice>=0)&(effect.sum(1)<1e-6)).sum()),
                 positive_dropped=int((removed&(utility>1e-4)).sum()),harmful_dropped=int((removed&(utility<-.0001)).sum()),
                 harmful_kept=int((ok&(utility<-.0001)).sum()),**stats)
    return result,view
