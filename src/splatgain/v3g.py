"""Reduced depth model for mutually exclusive structural edits on frozen sites."""
import numpy as np


def shortlist(A, r, b, w, c, *, coupled=True, quota=8, camera=2., old=1.):
    """Greedy additions for one possible action per row, without a dense P.

    Minimize .5 sum w_i(r_i - A_i x - c_i y_i - b_i a_i)^2
    + .5 camera ||x||^2 + .5 old ||y||^2.  The y_i are independent old
    surface offsets. The same six-dimensional x applies to every row.
    """
    A, r, b, w, c = (np.asarray(v, dtype=np.float64) for v in (A,r,b,w,c))
    n = len(r)
    if A.shape != (n,6) or any(v.shape != (n,) for v in (r,b,w,c)):
        raise ValueError('invalid row shapes')
    if (min(camera,old)<=0 or not np.isfinite([camera,old]).all() or (w<0).any()
            or quota<0 or any(not np.isfinite(v).all() for v in (A,r,b,w,c))):
        raise ValueError('invalid inputs')
    # Eliminate one local scalar per site before the shared camera.
    d = w*old/(old+w*c*c)
    DA = d[:,None]*A
    solved = np.linalg.solve(A.T@DA+camera*np.eye(6), DA.T)
    diag = d - (DA*solved.T).sum(1)
    first = b*d*(r-A@(solved@r))-.5*b*b*diag
    scores = first.copy()
    scores[(w<=0)|(b==0)] = -np.inf
    take = np.zeros(n, dtype=bool)
    for _ in range(min(n,quota)):
        j = int(scores.argmax())
        if not np.isfinite(scores[j]):
            break
        take[j] = True
        scores[j] = -np.inf
        if coupled:
            # Off-diagonals of P are -DA K^{-1} A^T D; no repeated site.
            scores += b*(DA@solved[:,j])*b[j]
    displacement = b*take
    pose = solved@(r-displacement)
    local = w*c*(r-displacement-A@pose)/(old+w*c*c)
    gain = displacement @ (d*(r-.5*displacement-A@(solved@(r-.5*displacement))))
    return take, pose, local, gain, first
