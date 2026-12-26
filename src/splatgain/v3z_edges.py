"""Two-sided depth discontinuities measured only after building the map."""
from dataclasses import dataclass
import numpy as np


def valid(z):
    return (z>=.30)&(z<=8.)&np.isfinite(z)


def separated(z,r):
    """Foreground with two valid, opposite samples at least 10 cm farther away.

    No wrapping, dilation of invalid depth, interpolation or RGB labels.
    The radius is in native image pixels. It is not a physical-width annotation.
    """
    if z.ndim!=2 or not isinstance(r,int) or r<1 or min(z.shape)<=2*r:
        raise ValueError("invalid depth grid or radius")
    ok = valid(z)
    center = np.zeros_like(ok)
    sides = np.zeros_like(ok)
    h,w = z.shape
    for dy,dx in ((0,r),(r,0),(r,r),(r,-r)):
        y0,y1 = abs(dy),h-abs(dy)
        x0,x1 = abs(dx),w-abs(dx)
        def index(k):
            return np.s_[y0+k*dy:y1+k*dy,x0+k*dx:x1+k*dx]
        i,j,k = index(-1),index(0),index(1)
        front = ok[i]&ok[j]&ok[k]&(z[i]-z[j]>.1000001)&(z[k]-z[j]>.1000001)
        center[j] |= front
        sides[i] |= front
        sides[k] |= front
    return center,sides&~center


def support(truth):
    return {r:separated(truth,r) for r in (3,7)}


def evaluate(truth,prediction,ctx):
    if truth.shape!=prediction.shape or not np.isfinite(prediction).all() or (prediction<0.).any():
        raise ValueError("invalid predicted depth")
    region = valid(truth)
    known = prediction>0.
    gap = prediction.astype("d")-truth
    err = np.abs(gap)
    correct = known&(err<=.1)
    mismatch = known&(gap<-.1)
    output = dict(valid=int(region.sum()),ok10=int((region&correct).sum()),
                  missing=int((region&~known).sum()),front=int((region&mismatch).sum()))
    for r,(fg,bg) in ctx.items():
        def put(name,test):
            output[f"r{r}_{name}"] = int(test.sum())
        shape,_ = separated(prediction,r)
        put("ridge",fg)
        put("side",bg)
        put("ok2",fg&known&(err<=.02))
        put("ok10",fg&correct)
        put("miss",fg&~known)
        put("too_far",fg&known&(gap>.10))
        put("predicted",shape&region)
        put("paired",shape&fg&correct)
        put("side_ok10",bg&correct)
        put("side_miss",bg&~known)
        put("side_false",bg&mismatch)
    return output


def rates(values):
    def percent(x,n):
        return 100*x/n if n else ""
    d = dict(valid=values["valid"],ok10_pct=percent(values["ok10"],values["valid"]),
             missing_pct=percent(values["missing"],values["valid"]),
             near_pct=percent(values["front"],values["valid"]))
    for r in (3,7):
        k = f"r{r}_"
        fg,bg,p = (values[k+name] for name in ("ridge","side","predicted"))
        d[k+"count"],d[k+"flank_count"] = fg,bg
        for m in ("ok2","ok10","miss","too_far"):
            d[k+m+"_pct"] = percent(values[k+m],fg)
        for m in ("side_ok10","side_miss","side_false"):
            d[k+m+"_pct"] = percent(values[k+m],bg)
        d[k+"paired_f1_pct"] = percent(2*values[k+"paired"],fg+p)
    return d
