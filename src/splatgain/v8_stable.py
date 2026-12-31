"""Strict inference fallback on groups whose six-dimensional solution is still imbalanced."""
import torch
from .v8_bound import Response,solve


class CheckedSolve:
    """Run again only when the joint variable violates the measured force balance."""
    def __init__(self,limit=.001):
        if not 0.<limit<1.:
            raise ValueError("invalid stationarity limit")
        self.limit=limit
        self.clear()

    def clear(self):
        self.calls=0
        self.retried=0
        self.before=[]

    def __call__(self,*args,steps=5,movable=True):
        value=solve(*args,steps=steps,movable=movable)
        error=value.stationarity
        self.calls+=error.numel()
        self.before.append(error.detach().max())
        which=torch.where((error>self.limit)|~torch.isfinite(error))[0]
        if not len(which):
            return value
        self.retried+=len(which)
        selected=[value.index_select(0,which)for value in args]
        repaired=solve(*selected,steps=max(18,steps+8),movable=movable)
        if not torch.isfinite(repaired.stationarity).all()or (repaired.stationarity>self.limit).any():
            raise ArithmeticError("camera remains out of balance after the second solve")
        return Response(*(old.index_copy(0,which,new)for old,new in zip(value,repaired,strict=True)))
