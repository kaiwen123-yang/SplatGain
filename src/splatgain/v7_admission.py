"""Apply the exact response policy from the matched second v7 cycle."""
import torch
from .v7_marginal import score as value


def response(field,alpha,n,stats,reverse,*,level=.665,boost=.05):
    gain,harm=value(stats)
    ratio=gain/(gain+harm+.005)
    support,breach,impact,blank=stats[:,14:].unbind(1)
    old=torch.arange(len(field),device=field.device)<n
    seen=torch.where(old,breach>1.3*support,support>1.6*breach)
    sure=torch.where(old,(stats[:,9]==0)&(stats[:,3]<.035),support>breach)
    fill=(~old)&(stats[:,8]>0)&(support>breach)
    allowed=((ratio>level)&seen&sure)|fill
    # Positive compensation in regions where additional opacity has geometric support.
    ga,ha=value(reverse)
    A=field[:n,10]
    ratio_up=ga/(ga+ha+.02)
    useful=(reverse[:,14]>.95*reverse[:,15])&(reverse[:,14]>.05)
    credit=useful*(ratio_up>.42)
    # Bound changes to ordinary rays, allow more only for a predicted hole repair.
    extra=torch.where((reverse[:,8]>0)&(ratio_up>.57),.28,boost)
    p=field.clone()
    p[:n,10]=torch.where(allowed[:n],alpha[:n],A+extra*credit*.4*A*(1.-A))
    p[n:,10]=alpha[n:]*allowed[n:]
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])
