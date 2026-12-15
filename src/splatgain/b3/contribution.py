"""Offline readout of paired transition counts. No query data at deployment."""
import numpy as np

SCALE = 100_000.
RAW_DENOMINATOR = 2**18
MODES = ("raw", "pooled", "views", "grouped", "risk")


def groups(poses, indices, translation=.10, angle_deg=10.):
    """First matching anchor in acquisition order. Rotation tolerance in degrees."""
    cos = np.cos(np.deg2rad(angle_deg))
    anchors, partition = [], []
    for v in indices:
        current = poses[v]
        for k, first in enumerate(anchors):
            ref = poses[first]
            trace = np.sum(current[:3, :3]*ref[:3, :3])
            if (np.linalg.norm(current[:3, 3]-ref[:3, 3]) <= translation+1e-12
                    and (trace-1)*.5 >= cos-1e-12):
                partition[k].append(v)
                break
        else:
            anchors.append(v)
            partition.append([v])
    return partition


def measure(d, mode):
    """Return per-ray weights within a view, and pose groups for diagnostics."""
    if mode not in MODES:
        raise ValueError("Unknown contribution estimator")
    poses, ids, n = d["poses"], d["query_ids"], d["nref"]
    if (poses.shape != (len(n),4,4) or ids.shape != n.shape or n.ndim != 1 or
            np.any(n < 0) or not np.isfinite(poses).all() or n.dtype.kind not in "iu"):
        raise ValueError("Invalid camera or support arrays")
    lookup = {}
    for i, uid in enumerate(ids):
        if uid in lookup:
            j = lookup[uid]
            if not (np.array_equal(poses[i], poses[j]) and n[i] == n[j] and
                    all(np.array_equal(d[key][:,i], d[key][:,j]) for key in ("single","double"))):
                raise ValueError("Conflicting source duplicates")
        else:
            lookup[uid] = i
    valid = [i for i in lookup.values() if n[i] > 0]
    if not valid:
        raise ValueError("No valid reference view")
    partition = groups(poses, valid)
    weights = np.zeros(n.shape, dtype=float)
    if mode == "raw":
        if n[valid].sum() > RAW_DENOMINATOR:
            raise ValueError("Raw-count control exceeds fixed capacity")
        weights[valid] = 1./RAW_DENOMINATOR
    elif mode == "pooled":
        weights[valid] = 1./n[valid].sum()
    elif mode == "views":
        weights[valid] = 1./(len(valid)*n[valid])
    else:
        for g in partition:
            weights[g] = 1./(len(partition)*len(g)*n[g])
    return weights, partition


def components(counts, weights, nref, penalty):
    """Positive and negative normalized cost flow; unmatched predictions remain."""
    if (counts.ndim != 4 or counts.shape[1:] != (len(nref),4,4)
            or counts.dtype.kind not in "iu" or (counts < 0).any()
            or not np.all(counts.sum(axis=(-2,-1)) == nref)):
        raise ValueError("Changed paired support")
    cost = np.array([1.+penalty, 0., 1., 1.])
    diff = (cost[:, None]-cost[None, :]) / (1.+penalty)
    total = np.einsum("nvij,v->nij", counts, weights)
    positive = (total * np.maximum(diff,0.)).sum((1,2))
    negative = (total * np.maximum(-diff,0.)).sum((1,2))
    mass = positive + negative
    if (mass > 1.+1e-10).any():
        raise ValueError("Mass is not a subprobability")
    return positive, negative


def targets(d, mode):
    w, partition = measure(d, mode)
    penalty = .5 if mode == "risk" else 0.
    pos, neg = components(d["single"], w, d["nref"], penalty)
    joint_pos, joint_neg = components(d["double"], w, d["nref"], penalty)
    if not (np.all(d["single"].sum(2) == d["full_counts"])
            and np.all(d["double"].sum(2) == d["full_counts"])):
        raise ValueError("Changed full branch on a view")
    a,b = d["edges"].T
    m = (1+penalty)*SCALE*(pos-neg)
    I = m[a]+m[b]-(1+penalty)*SCALE*(joint_pos-joint_neg)
    view_mass = w*d["nref"]
    view_mass /= view_mass.sum()
    return dict(pos=pos, neg=neg, m=m, interaction=I, groups=partition,
                view_mass=view_mass, effective=float(1./(view_mass@view_mass)))
