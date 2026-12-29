"""Use the remaining exposure groups to assess destructive and additive edits separately."""
import torch
from .v7_arbitrate import measures,permutation
from .v7_revisit import decide


def policies(evidence,x,y,prior,n):
    if len(x)!=len(y)or len(x)!=len(prior)or n>len(x):
        raise ValueError("edits must refer to the same address set")
    if not ((x==prior)|(y==prior)).all():
        raise ValueError("the existing choice must be a subset")
    old=torch.arange(len(x),device=x.device)<n
    lower=(x>y)&old
    higher=y>x
    selected=prior!=x
    existing=decide(evidence,x,y,n)
    gain,cost,raw=measures(evidence[:,None])
    data=raw[:,0]
    mend,damage,recover,lost,clear,near,brighter,darker,hit,through,active,absent=data[...,6:18].unbind(-1)
    visibility=(active.sum(1)>.005).all(0)
    benefit=gain[:,0]-cost[:,0]+.50*clear-.75*near-.90*lost-.60*damage
    compatible=(benefit.sum(0).amin(0)>=-.001)&(benefit.sum(1).amin(0)>=-.001)
    value=benefit.sum((0,1))
    def total(q):
        return q.sum((0,1))
    good=total(mend+clear+2.*recover)
    bad=total(damage+2.*near+5.*lost)
    valid=visibility&compatible&(value>.002)
    real=total(through)>1.5*total(hit)
    solid=total(hit)>2.*total(through)
    useful=good>1.7*bad
    down=lower&valid&real&useful&(total(clear)>0.)
    up=higher&valid&solid&useful
    # Do not allow a local preference for disocclusion to remove another observed surface.
    clean=total(lost+damage+near)==0.
    tolerate=(total(lost)==0.)&(good>6.*bad)
    broad=down|up
    gate=(down&clean)|(up&tolerate&(total(near)==0.))
    fill=higher&solid&(total(recover)>total(lost))&clean&(value>0.)
    replace=gate|fill
    optional=(selected&higher&solid&clean)|fill
    constrained=(down&tolerate)|(up&clean)|fill
    restore=(selected&higher)|(selected&lower&valid&real&tolerate)
    return dict(positive=selected&higher,positive_old=selected&higher&old,positive_birth=selected&higher&~old,
          remaining=existing["safe"],remaining_clean=existing["clean"],agree=selected&existing["safe"],
          lower_guard=restore,only_fill=fill,additive=optional,wide=broad,guard=replace,strict=constrained,
          lower=constrained&lower,higher=constrained&higher,weak=restore.float()*.5,
          shuffled=permutation(restore,x,y))
