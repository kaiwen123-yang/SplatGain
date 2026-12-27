"""Require corroboration across different frame pairs before trusting a large pose revision."""
import numpy as np
from scipy.spatial import cKDTree
from .v3v_graph import rigid


def correction(T, i, j, x, y):
    rot, trans = rigid(x, y, np.ones(len(x)))
    fit = np.eye(4)
    fit[:3, :3], fit[:3, 3] = rot, trans
    return T[j] @ fit @ np.linalg.inv(T[i])


def select(T, links, *, distance=.065, interval=5, required=2):
    if not links:
        return [], np.empty(0, dtype=int)
    if not 0<distance<1. or required<1 or interval<1:
        raise ValueError("invalid neighborhood")
    ij = np.array([[i,j] for i,j,*_ in links])
    if ((ij<0) | (ij>=len(T))).any() or (ij[:,0]>=ij[:,1]).any():
        raise ValueError("edge with absent endpoint")
    C = np.stack([correction(T,i,j,x,y) for i,j,x,y,_ in links])
    tree = cKDTree(ij)
    matches = tree.query_ball_point(ij, r=interval, p=np.inf)
    support = np.zeros(len(links), dtype=int)
    target = np.vstack((np.eye(3), -np.eye(3)))*.7
    for k, ((i,j), group) in enumerate(zip(ij, matches, strict=True)):
        if j-i<=8:
            continue
        u = np.asarray(group)
        u = u[(ij[u, 0]!=i) & (ij[u, 1]!=j) & (ij[u, 1]-ij[u, 0]>8)]
        if not len(u):
            continue
        witness = target+T[i,:3,3]
        diff = C[u]-C[k]
        displacements = witness[None]@diff[:,:3,:3].transpose(0,2,1) + diff[:,None,:3,3]
        error = np.sqrt(np.mean((displacements**2).sum(2),axis=1))
        # Greedy disjoint corroborators. Never count many links to one image as independent support.
        used = {i, j}
        for m in np.argsort(error,kind="stable"):
            if error[m] > distance:
                break
            a,b = ij[u[m]]
            if a not in used and b not in used:
                used.update((a,b))
                support[k] += 1
    return [link for link,n in zip(links,support,strict=True)
            if link[1]-link[0]<=8 or n>=required], support
