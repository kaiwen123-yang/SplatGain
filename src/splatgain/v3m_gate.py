"""Exploratory locked slots. A refused edit cannot be replaced with a lower-ranked site."""
import torch

GATES={'lock':'dual','mlplock':'mlp','rulelock':'direct'}


def lock(f,out=None):
    raw=f['direct'].masked_fill(~f['valid'],-torch.inf)
    # Fix the same 64 opportunities using only the immediate measurements.
    slots=raw.amax(1).argsort(stable=True,descending=True)[:64]
    value=raw if out is None else out[1].masked_fill(~f['valid'],-torch.inf)
    best,action=value[slots].max(1)
    cur=f['current'][slots,action,0]
    prev=f['past'][slots,action,0]
    accept=(best>0)&(cur>=0)&(prev>=0)&((cur+prev)>0)
    if out is not None:
        # Use the same asymmetric margin on the two predictive heads of both networks.
        effect=out[2][slots,action]
        accept&=effect[:,0]>1.25*effect[:,1]
    act=torch.full((len(raw),),-1,dtype=torch.long)
    act[slots[accept]]=action[accept]
    return act
