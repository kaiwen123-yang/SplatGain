"""Small regional readers: local MLP, ordinary attention and support-biased attention."""
import torch
from torch import nn


class PatchReader(nn.Module):
    def __init__(self, kind, width=16):
        super().__init__()
        if kind not in ("mlp","plain","geometry","visible"):
            raise ValueError(kind)
        self.kind = kind
        self.embedding = nn.Linear(51,width)
        self.norm = nn.LayerNorm(width)
        self.mix = (nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
                    if kind=="mlp" else nn.MultiheadAttention(width,2,batch_first=True))
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),
                                nn.Linear(2*width,width))
        self.read = nn.Linear(width,6)

    def forward(self, evidence, centres):
        x = self.embedding(evidence.log1p().flatten(-2))
        z = self.norm(x)
        if self.kind=="mlp":
            y = self.mix(z)
        else:
            bias = None
            if self.kind in ("geometry","visible"):
                # Original smoothed bias treats an empty key as fully supported.
                # The 'visible' control masks keys without valid historical support.
                support = (evidence[...,1].sum(2)+1)/(evidence[...,0].sum(2)+1)
                dist2 = (centres[:,:,None]-centres[:,None]).square().sum(-1)
                bias = -.5*dist2+support[:,None].log()
                if self.kind=="visible":
                    valid = evidence[...,1].sum(2)>0
                    # Entirely unobserved scenes have no usable context.
                    skip = ~valid.any(1)
                    bias = bias.masked_fill(~(valid|skip[:,None])[:,None],float("-inf"))
                bias = bias.repeat_interleave(2,0)
            y = self.mix(z,z,z,attn_mask=bias,need_weights=False)[0]
            if self.kind=="visible":
                y = y.masked_fill(skip[:,None,None],0.)
        x = x+y
        return nn.functional.softplus(self.read(x+self.ff(x))).unflatten(-1,(3,2))


def choose(prediction, count):
    score = prediction[...,0]-prediction[...,1]
    actions = torch.cat((torch.zeros_like(score[...,:1]),score),dim=-1).argmax(-1)
    return actions.masked_fill(count==0,0)
