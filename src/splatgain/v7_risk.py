"""Admit value-ranked edits subject to geometric visibility constraints."""
import torch
from .v7_coverage import compensation
from .v7_marginal import score


def probabilities(stats):
    g,h=score(stats)
    return g/(g+h+.005)


def admit(g,op,n,stats,critical,confidence,*,threshold=.68,reserve=.08,strict=True):
    """The model can decline. It cannot override an observed loss of coverage."""
    assert confidence.shape==op.shape==(len(g),)
    old=torch.arange(len(g),device=g.device)<n
    support,breach,impact,blank=stats[:,14:].unbind(1)
    visible=impact>.025
    permission=torch.where(old,breach>1.3*support,support>1.6*breach)
    rescue=(~old)&(stats[:,8]>0)&(support>breach)
    keep=((confidence>threshold)&permission)|rescue
    if strict:
        keep[:n]&=(stats[:n,9]==0)&(stats[:n,3]<.035)&(critical[:,6]<.03)
    keep&=visible
    keep[:n]&=op[:n]<g[:n,10]
    lift=compensation(critical,"care")*reserve
    base=g[:n,10]
    revised=g[:n].clone()
    revised[:,10]=torch.where(keep[:n],op[:n],base+lift*.4*base*(1.-base))
    return torch.cat([revised,g[n:][keep[n:]]]),keep
