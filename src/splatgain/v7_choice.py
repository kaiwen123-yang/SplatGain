"""Motion evidence seen by each site excludes that site's own direct vote.

The six candidate views are rendered from the unchanged map before prediction.
The site-conditioned evidence is coupled to both local priors and camera motion.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .v7_anchor import AnchorUpdate,candidates
from .v7_responsibility import WIDTH,update
from .v7_system import precision,schur,message


def other_votes(global_logits,utilities,weights):
    """All sites receive the same camera hypotheses but different excluded measurements."""
    w=weights[...,None]
    votes=utilities*w
    acc=votes.sum(1,keepdim=True)
    total=w.sum(1,keepdim=True)
    full=global_logits+acc[:,0]/total[:,0].clamp_min(1.)
    conditional=global_logits[:,None]+(acc-votes)/(total-w).clamp_min(1.)
    return full.softmax(-1),conditional.softmax(-1)


def factual_stats(delta):
    # The likelihood columns are hypothetical changes in a single write, never labels.
    base=delta[...,3]+.15*delta[...,2]
    before=delta[...,:1,3]+.15*delta[...,:1,2]
    attenuation=delta[...,7]+.15*delta[...,6]
    addition=delta[...,11]+.15*delta[...,10]
    raw=torch.stack([before-base,base-attenuation,base-addition],-1)
    return torch.cat([delta,raw*5.],-1)


def reweight(b,w,statistics,posterior):
    # A camera move can expose a different peak. Marginalize support before coupling
    # an inaccurate source to the previously visible old layer.
    explained=(statistics*posterior[...,None]).sum(-2)
    present,mass,blocked=explained[...,13],explained[...,15],explained[...,12]
    new,old,link,lo,ln=w
    consistency=(.30+.70*(present+blocked).clamp(0,1))
    reliable=.35+.65*(1.-blocked)
    weights=(new,old,link*consistency,lo*(.55+.90*mass),ln*reliable)
    return weights,explained


class OpticalUpdate(AnchorUpdate):
    def __init__(self,kind="joint",width=WIDTH):
        super().__init__(kind,width)
        self.context=nn.Sequential(nn.Linear(23,64),nn.SiLU(),nn.Linear(64,64))
        self.view=nn.Sequential(nn.Linear(64,width),nn.LayerNorm(width))
        self.inspect=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,65))
        self.action=nn.Sequential(nn.Linear(23+4,128),nn.SiLU(),nn.Linear(128,width),nn.LayerNorm(width))
        self.value=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3))
        nn.init.normal_(self.value[-1].weight,std=.002)
        nn.init.zeros_(self.value[-1].bias)

    def material(self,b,local,variant):
        return local

    def feedback(self,b,z,r,terms,prior,fixed,variant):
        return message(b,terms,fixed=fixed,prior=prior)

    def terminal(self,b,z,raw,w,prior,fixed,variant):
        x,uv,_=schur(b,w,fixed=fixed,prior=prior)
        return x,uv,None

    def field(self,b,r,x,uv,variant,world):
        return update(b,r,x,uv,variant)

    def readout(self,b,z,raw,x,uv,world,variant):
        return {}

    def votes(self,z,b,statistics,emb,motion,step,variant):
        n=b["px"].size(1)
        probe=self.inspect(z[:,:n]).float()
        q=probe[...,None,:64]
        prior=self.select[step](z[:,n:]).float()
        with torch.autocast(device_type=z.device.type,enabled=False):
            if self.pool:
                # Same projections, bounded gates and information, without normalized QK interaction.
                score=(q.sigmoid()*emb.float().tanh()).mean(-1)*4.
            else:
                score=(F.normalize(q,dim=-1)*F.normalize(emb.float(),dim=-1)).sum(-1)*3
            # A bounded learned confidence weights the counterfactual optical improvement.
            valid=b["legal"].float()
            reliability=(.05+.95*probe[...,64].sigmoid())*valid
            vote=(statistics[...,20]*8.+score).clamp(-6.,6.)
            p,exclude=other_votes(prior[...,0],vote,reliability)
            mu=(p[...,None]*motion).sum(1)
            prec=200.+6000.*torch.sigmoid((p[...,None]*prior[...,1:]).sum(1))
            if variant=="flatpose":
                mu=motion[:,-1]
            if variant=="loose":
                prec=prec*0.
            return (mu,prec),exclude

    def forward(self,b,variant="live",*,write=True):
        if variant not in ("live","fixed","neutral","retain","nobirth","mute","permute","blank",
                           "wrongpose","flatpose","loose","nochoice","uniform","protect"):
            raise ValueError(variant)
        n=b["px"].size(1)
        with torch.autocast(device_type=b["g"].device.type,enabled=False):
            descriptors,tokens,motion=candidates(b,variant)
            delta=b["alternatives"]
            if variant=="blank":
                delta=delta[:,:,:1].expand_as(delta)
            if variant=="wrongpose":
                delta=delta.roll(1,0)
            if variant=="nochoice":
                delta=delta*0.
            if self.kind=="shuffled":
                delta=delta.roll(17,1)
            stat=factual_stats(delta)
        sight=self.sight(b["views"])
        optics=self.context(stat)
        z=self.input(torch.cat([b["features"],sight.mean(-2)],-1))
        local=z+self.local(descriptors)*.4+self.view(optics.mean(-2))*.35
        local=self.material(b,local,variant)
        global_state=self.motion(tokens)+.35*self.view(optics.mean(1))
        z=torch.cat([local,global_state],1)
        for layer in self.layers[:3]:
            z=layer(z)
        first=self.heads[0](z[:,:n]).float()
        prior,p=self.votes(z,b,stat,optics,motion,0,variant)
        query=self.q(z[:,:n]).unflatten(-1,(2,32))
        with torch.autocast(device_type=z.device.type,enabled=False):
            key=sight[...,:64].float().unflatten(-1,(2,32))
            q=query.float()[...,None,:,:]
            score=(F.normalize(q,dim=-1)*F.normalize(key,dim=-1)).sum(-1)*5
            available=torch.stack([b["available"],b["known"]],-1).float()
            if self.pool or variant=="uniform":
                score=score*0.
            attn=score.masked_fill(available==0,-1.e4).softmax(-2)*available
            gates=(key.sigmoid()+q.sigmoid())*.5
            visual=(attn[...,None]*gates*sight[...,None,64:].float()).sum(-3).flatten(-2)
            filters=attn*available.sum(-2,keepdim=True)*gates.mean(-1)
            fixed=variant=="fixed"
            terms,counter=reweight(b,precision(b,first,filters),stat,p)
            feed,cost=self.feedback(b,z[:,:n],first,terms,prior,fixed,variant)
            if self.outer or variant=="mute":
                feed=torch.zeros_like(feed)
                # The external solver still has all image evidence, but no fitted costs.
                cost_info=torch.zeros_like(cost)
            else:
                cost_info=(cost-cost[...,:1]).asinh()
            if variant=="permute":
                feed=feed.roll(17,1)
                cost_info=cost_info.roll(17,1)
            msg=torch.cat([first+feed.clamp(-20,20),visual],-1)
        response=self.reply(msg)+.45*self.action(torch.cat([counter,cost_info],-1))
        z=torch.cat([z[:,:n]+response.to(z.dtype),z[:,n:]],1)
        for layer in self.layers[3:]:
            z=layer(z)
        raw=first[...,:26]+self.heads[1](z[:,:n]).float()
        terminal,prob=self.votes(z,b,stat,optics,motion,1,variant)
        predicted=self.value(z[:,:n]).float()
        with torch.autocast(device_type=z.device.type,enabled=False):
            if variant=="neutral":
                raw=torch.cat([raw[...,:4]*0.,raw[...,4:]],-1)
            w,_=reweight(b,precision(b,raw,filters),stat,prob)
            x,uv,world=self.terminal(b,z[:,:n],raw,w,terminal,fixed,variant)
            out=dict(x=x,uv=uv,mu=terminal[0],prec=terminal[1],initial=prior[0],raw=raw,first=first,
                     predicted=predicted,cost=cost)
            out.update(self.readout(b,z[:,:n],raw,x,uv,world,variant))
            if write:
                out["field"],out["actions"]=self.field(b,raw,x,uv,variant,world)
            return out
