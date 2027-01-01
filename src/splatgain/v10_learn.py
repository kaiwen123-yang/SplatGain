"""Competition through the response of other sites to one common camera."""
import torch
from torch.nn import functional as F

from .v9_partition import Editor, partition, decode, supervised
from .v9_options import HYP


def cross_effect(state, utility, live):
    """Off-site derivative of posterior utility under action logit perturbations.

    u[j,h] is expected detached physical value at site j conditional on h.
    Return E[p_i(a|h) (sum_{j!=i} u[j,h] - its posterior mean)].
    There is no contribution from the site's own utility.
    """
    prob=state.probability
    score=(prob[...,1:]*utility).sum(-1)*live[...,None]
    other=score.sum(1,keepdim=True)-score
    p=state.camera[:,None]
    centred=other-(other*p).sum(-1,keepdim=True)
    return (prob*(p*centred)[...,None]).sum(2)*live[...,None]


def intervention(state,packet):
    # Same measured costs and supports as the ordinary controls.
    u=packet["initial"].detach().tanh()
    r=cross_effect(state,u,packet["live"])
    size=packet["live"].sum(1,keepdim=True).clamp_min(1).sqrt()
    return ((r[...,1:]-r[...,:1])*6./size[...,None]).tanh()


class Joint(Editor):
    """Same width, block count and heads as each of the matched controls."""
    def __init__(self,kind="joint",width=768,heads=12,depth=6):
        super().__init__("conditional" if kind=="joint" else kind,width,heads,depth)
        self.variant=kind

    def forward(self,packet,variant="live"):
        valid,live=packet["valid"],packet["live"]
        x=torch.cat((packet["record"].flatten(2),valid.float()),-1)
        z=self.embed(x)*live[...,None]
        states=[]
        correction=0.
        for i,module in enumerate(self.blocks):
            z=module(z,self.kind,None,live)
            if (i+1)%(len(self.blocks)//2):
                continue
            raw=self.explain[len(states)](z).float()
            with torch.autocast(device_type=x.device.type,enabled=False):
                logits=packet["initial"]+decode(raw,valid)+correction
                answer=partition(logits,valid)
                states.append(answer)
                if len(states)==2:
                    break
                action=answer.action
                if self.variant=="joint" and variant!="mute":
                    effect=intervention(answer,packet)
                    if variant=="reverse":
                        effect=-effect
                    elif variant!="live":
                        raise ValueError(variant)
                    correction=effect[:,:,None,:]*valid[:,:,None]
                    action=action+F.pad(effect,(1,0))
                response=torch.cat([action,answer.cavity],-1)
                if self.variant=="outer":
                    response=raw[...,:4+HYP].tanh()
            z=z+self.return_message(response)*live[...,None]
        return tuple(states)


def loss(states,stats,veto,valid):
    """Use a separate counterfactual collision penalty only in the fitting target."""
    target=stats.clone()
    target[...,0]-=veto.float()*(target[...,0].clamp_min(0.)+2.)
    return supervised(states,target,valid)
