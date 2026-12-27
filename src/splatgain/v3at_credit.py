"""Exact three-factor accounting of changes between two already rendered map policies."""
import itertools
import numpy as np

NAMES = ("camera", "old", "new")
LEVELS = ("good","close","far","missing")


def classify(truth, z):
    ref = np.asarray(truth, float)
    depth = np.asarray(z, float)
    if (ref.shape!=depth.shape or not np.isfinite(ref).all() or not np.isfinite(depth).all()
            or (ref<.3).any() or (ref>8.).any() or (depth<0.).any()):
        raise ValueError("paired valid metric depths required")
    gap = depth-ref
    status = ((gap<-.10).astype("u1") + 2*(gap>.10).astype("u1"))
    status[depth==0.] = 3
    return status


def transitions(a,b):
    x,y = np.asarray(a),np.asarray(b)
    if (x.shape!=y.shape or x.dtype.kind not in "iu" or y.dtype.kind not in "iu"
            or (x<0).any() or (x>3).any() or (y<0).any() or (y>3).any()):
        raise ValueError("need matching status codes in [0,3]")
    key = 4*x.astype("i8")+y.astype("i8")
    histogram = np.bincount(key.ravel(), minlength=16).reshape(4,4)
    return {v+"_"+w:int(n) for v,row in zip(LEVELS,histogram,strict=True)
            for w,n in zip(LEVELS,row,strict=True)}


def split(values):
    """Shapley contributions, full inclusion-exclusion coefficients, and first/last effects."""
    if len(values)!=8 or set(values)!=set(range(8)) or not all(np.isfinite(v) for v in values.values()):
        raise ValueError("all eight subsets are required")
    h = np.array([values[i] for i in range(8)],dtype=float)
    u = h.copy()
    for bit in (1,2,4):
        for j in range(8):
            if j&bit:
                u[j] -= u[j^bit]
    effect = np.zeros(3)
    for order in itertools.permutations(range(3)):
        k = 0
        for index in order:
            j = k | (1<<index)
            effect[index] += h[j]-h[k]
            k = j
    effect /= 6.
    for i in range(3):
        check = sum(u[k]/k.bit_count() for k in range(1,8) if k&(1<<i))
        if abs(check-effect[i])>1.e-7:
            raise ArithmeticError("interaction and path averages disagree")
    if abs(effect.sum()-(h[-1]-h[0]))>1.e-7:
        raise ArithmeticError("attributions do not add to the total")
    row = dict(delta=h[-1]-h[0],initial=h[0],final=h[-1])
    for j,k in enumerate(NAMES):
        row[k] = effect[j]
        row[k+"_first"] = h[1<<j]-h[0]
        row[k+"_last"] = h[7]-h[7^(1<<j)]
    row.update(camera_old=u[3],camera_new=u[5],old_new=u[6],triple=u[7])
    return row
