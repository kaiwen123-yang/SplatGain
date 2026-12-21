"""Supplement: block commitment unless the two available measurements each predict a net gain."""
from contextlib import contextmanager
import torch,cv2,sys,os,numpy as np
from experiments import v3q_stream as writer
from experiments.v3q_protocol import publish,read,DATA,PUB
from splatgain.v3q_policy import action,accepted,key,SEEDS,K,charge

ARMS=('veto','vetomlp','vetodirect')
GRID=[(a,k) for k in SEEDS for a in ARMS[:2]]+[('vetodirect',0)]
PAIR=dict(zip(ARMS,('skip','skipmlp','skipdirect')))


def supported(f,plan):
    # Last 30 features: two asinh-compressed measured outcomes followed by six validity flags.
    # Each proposal is looked up only at its own row and action.
    x=f['features'][:,-5*K:-K].reshape(len(plan),2,K,2)
    v=torch.sinh(x[torch.arange(len(plan)),:,plan.clamp_min(0),:])
    gain=(v[:,:,0]-v[:,:,1])*(plan>=0)[:,None]
    return bool((gain.sum(0)>0.).all())


def initial(p,a,net):
    action_ids,weight=action(p,PAIR[a],net)
    if not supported(p.inputs,action_ids):
        action_ids=torch.full_like(action_ids,-1)
    return action_ids,weight


def retain(p,a,net,plan,obs):
    if not charge(plan):return plan.clone()
    return accepted(p,PAIR[a],net,plan,obs)


@contextmanager
def variant(module):
    old=module.action,module.accepted,writer.SKIP
    try:
        module.action=initial
        module.accepted=retain
        writer.SKIP=(*writer.SKIP,*ARMS)
        yield
    finally:module.action,module.accepted,writer.SKIP=old


def run(n):
    from experiments import v3q_board as b
    from experiments.v3o_render import score,metric
    with variant(b):
        b.NAMES=ARMS
        b.LIMITED=()
        def emit(folder,name,rows):publish(folder,'veto_decisions' if name=='decisions' else name,rows)
        b.publish=emit
        b.build(n)
    net=metric()
    for name in ARMS:score(n,name,net,reference='coupled')


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=='map':
        with variant(writer):
            writer.JOBS=GRID
            writer.worker()
    elif sys.argv[1]=='score':
        from experiments import v3q_eval as E
        E.REF=[];E.JOBS=GRID
        E.run(int(sys.argv[2]),3)
    else:run(int(sys.argv[1]))
