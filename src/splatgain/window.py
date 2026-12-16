"""Small RGB-D window solver. A single camera increment is shared by every edit.

The residual callback takes a *normalized* increment and two birth bits.
No evaluation pose, truth label, or future observation is part of this API.
"""
from dataclasses import dataclass

import numpy as np

from .competition import profile_edits
from .geometry import so3_exp

ACTIONS = np.array([[0,0],[1,0],[0,1],[1,1]],dtype=np.int64)
# Translation in m, rotation in rad, surface normal displacement in m and log size.
UNITS = np.array([.01,.01,.01,.008,.008,.008,.025,.10])
LIMIT = np.array([3.,3.,3.,2.5,2.5,2.5,2.,2.])
RIDGE = np.array([6.,6.,6.,6.,6.,6.,12.,12.])


def camera(base, x):
    t = base.copy()
    t[:3,3] += base[:3,:3]@(x[:3]*UNITS[:3])
    t[:3,:3] = base[:3,:3]@so3_exp(x[3:6]*UNITS[3:6])
    return t


@dataclass
class Choice:
    x: np.ndarray
    action: int
    loss: float


def robust(r):
    return float((np.sqrt(1.+r*r)-1.).sum())


def linearize(fn, x, a, h=.02):
    """r(x+dx) approximately r(x) - J dx. Includes pose-dependent birth placement."""
    r = fn(x,a)
    columns = [(r-fn(x+d,a))/h for d in np.eye(len(x))*h]
    return r, np.column_stack(columns)


def optimize(residual, available=(True,True), steps=2):
    """Compare the same legal menus with fixed matches and nested optimization."""
    if steps<1 or len(available)!=2:
        raise ValueError("two groups and positive iteration count required")
    legal = np.flatnonzero((ACTIONS<=np.asarray(available,int)).all(1))
    zero = np.zeros(8)
    cache = {}
    def obs(x,a):
        key = (int(a),x.tobytes())
        if key not in cache:
            r = np.asarray(residual(x,ACTIONS[a]),float)
            if r.ndim!=1 or not len(r) or not np.isfinite(r).all():
                raise ValueError("invalid residual vector")
            cache[key] = r
        return cache[key]

    def propose(x,a):
        y = np.clip(x,-LIMIT,LIMIT)
        value = robust(obs(y,a))+.5*np.dot(RIDGE*y,y)
        return Choice(y,int(a),float(value))

    def best(items):
        return min(items,key=lambda z:(z.loss,z.action))

    def refine(start,indices):
        q = start
        for _ in range(steps):
            r,J = linearize(obs,q.x,q.action)
            w = 1./np.sqrt(1.+r*r)
            lhs = J.T@(w[:,None]*J)+np.diag(RIDGE)
            rhs = J.T@(w*r)-RIDGE*q.x
            dx = np.zeros(8)
            dx[indices] = np.linalg.solve(lhs[indices,indices],rhs[indices])
            z = best((q, propose(q.x+dx,q.action),propose(q.x+.5*dx,q.action)))
            if z is q:
                break
            q = z
        return q

    fixed = {a:propose(zero,a) for a in legal}
    r,J = linearize(obs,zero,0)
    B = np.column_stack([r-obs(zero,a) if a in legal else np.zeros_like(r) for a in (1,2)])
    table = profile_edits(r,J,B,ACTIONS[legal],RIDGE,1./np.sqrt(1.+r*r))
    idx = int(np.argmax(table.gain))
    joint = propose(table.correction[idx],legal[idx])
    seq_x = refine(fixed[0],slice(None))
    seq = best(propose(seq_x.x,a) for a in legal)
    proposals = {a:refine(fixed[a],slice(None)) for a in legal}
    profiled = best(proposals.values())
    # Cross the re-estimated continuous solution and the discrete proposal.
    results = dict(keep=fixed[0],standard=fixed[legal[-1]],add=best(fixed.values()),
                   pose=refine(fixed[0],slice(0,6)),old=refine(fixed[0],slice(6,8)),
                   continuous=seq_x,sequential=seq,profile=joint,
                   locked=proposals[seq.action],swap=propose(seq_x.x,profiled.action),
                   all_refit=proposals[legal[-1]],branch=profiled)
    stats = dict(evaluations=len(cache),interaction=float(table.interaction[0,1]),
                 local_gain=float(table.gain[idx]),choices=len(legal))
    return results, stats
