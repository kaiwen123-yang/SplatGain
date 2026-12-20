"""Two causal directed relations, separate location and action policies, single-edit credit."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3k_learn import Tower,objective as grouped
from .v3j_learn import prepare

ARMS=('trace','pool','noedge','group','short','shuffle')


def relations(x,revision):
    """Visibility competition and possible ownership changes from *past* RGB-D only.

    Edges join rows keyed by the same candidate UID vector in both views. The UID
    number has no metric meaning. No branch outcomes enter this function.
    """
    if len(x['ids'].unique())!=len(x['ids']):raise ValueError('nonunique UID')
    p=x['p'][:,:3]
    old,cur=x['old'],x['cur']
    def evidence(view):
        T=view['T']
        depth=((p-T[:3,3])@T[:3,:3])[:,2]
        ok=view['inside'].bool()&(view['obs'][...,3]>.12)&(depth[:,None]>.05)
        support=ok.float().mean(1)
        alpha=view['pre'][:,:,4].clamp(0,1)
        trans=(1-alpha)*ok
        visible=trans.mean(1)
        match=(trans*(-(view['obs'][...,3]-depth[:,None]).abs()/.04).exp()).mean(1)
        xy=view['uv'][:,0]
        radius=(xy[:,None]-xy[None]).square().sum(2)
        dz=depth[:,None]-depth[None]
        overlap=(-radius/72.).exp()*support[:,None]*support[None]
        front=overlap*(dz/.035).sigmoid()*(.2+visible[None])
        return front,overlap*(-dz.abs()/.075).exp(),visible,match
    a,b,u,v=evidence(old)
    c,d,w,z=evidence(cur)
    # Receiver i queries the old and new possible occluders j, then the
    # competitors for the same depth observation after the last write.
    movement=(revision[:,3:6].norm(dim=1)/.015).clamp(max=2.)
    edge=torch.stack((.5*a+c+(a-c).abs(),
                      (d+.5*b)*(.1+movement[None]+(z-v).abs()[None]+(w-u).abs()[:,None])))
    edge*=1-torch.eye(len(p),device=p.device)
    return edge/edge.sum(-1,keepdim=True).clamp_min(.25)


def packet(x,rev):
    f,props=prepare(x,rev)
    f['edges']=relations(x,rev)
    return f,props


class Directed(Tower):
    def __init__(self,kind,outputs,width,heads,depth):
        super().__init__(kind,outputs,width,heads,depth)
        self.proj=nn.Linear(2*148,width,bias=False)

    def forward(self,x,edges):
        messages=torch.cat(tuple((edges@x).unbind(0)),dim=1)
        h=self.embedding(x)+.25*self.proj(messages)
        for layer in self.blocks:
            h=layer(h,None,None)
        return self.final(h).float()


class Policy(nn.Module):
    def __init__(self,arm='trace',width=768,heads=12,depth=3):
        super().__init__()
        if arm not in ARMS:raise ValueError('unsupported arm')
        self.cfg=dict(arm=arm,width=width,heads=heads,depth=depth)
        kind='mlp' if arm=='pool' else 'plain'
        self.select=Directed(kind,1,width,heads,depth)
        self.action=Directed(kind,4,width,heads,depth)

    def forward(self,f):
        valid=f['valid']
        a=torch.cat([f['current'],f['past'],valid[...,None].float()],-1)
        x=torch.cat([f['static'],f['hist'],a.flatten(1)],1)
        edge=f['edges']
        if self.cfg['arm']=='noedge':edge=torch.zeros_like(edge)
        if self.cfg['arm']=='shuffle':edge=edge.roll((73,73),(1,2))
        prior=(.5*f['direct']).asinh()
        with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
            location=self.select(x,edge)[:,0]
            action=self.action(x,edge)
        return location+.35*prior.masked_fill(~valid,-1.e4).amax(1),action+.35*prior


def objective(net,f,y,valid,pairs,weights):
    score,pred=net(f)
    loss,part=grouped(lambda _:(score,pred),f,y,valid)
    # Signed total change includes displaced pixels, even those outside the focal UID.
    # Regression is contrastive, i.e. invariant to a per-site Q offset.
    diff=pred[:,None,:]-pred[:,:,None]
    reg=F.smooth_l1_loss(diff,pairs,reduction='none',beta=.5)
    rank=F.softplus(-pairs.sign()*diff)*pairs.abs().clamp(max=1.)
    extra=(weights*(reg+.2*rank)).sum()/weights.sum().clamp_min(1.)
    if net.cfg['arm']=='group':extra=extra*0.
    return loss+.2*extra,torch.cat((part,extra.detach()[None]))
