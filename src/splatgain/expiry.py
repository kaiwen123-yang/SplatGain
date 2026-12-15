"""Reversible widening with a causal clock. It never decides from the final time."""
import numpy as np


def active_codes(codes,age,extra,rule):
    if not (codes.shape==age.shape==extra.shape) or (age<0).any() or (extra<0).any():
        raise ValueError("invalid point ages or matches")
    if rule=="always":
        return codes
    if rule in ("age1","age2","age3"):
        expired = age>=int(rule[-1])
    elif rule=="seen":
        expired = extra>=1
    elif rule=="seen2":
        expired = extra>=2
    elif rule=="both":
        expired = (extra>=1)|(age>=2)
    else:
        raise ValueError("unknown lifetime")
    return np.where((codes==6)&expired,0,codes)
