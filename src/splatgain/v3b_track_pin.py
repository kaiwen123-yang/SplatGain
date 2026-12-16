"""Two-vote endpoint control. Preserve the old boundary and pin the newest camera."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .odometry import motion
from .v3_track import change, delta
from .v3_track_graph import system


def pin(initial, edges, targets, steps=8):
    """Minimise the same interior loss under an additional endpoint equality.

    Interpolation provides a feasible initial path. Its objective and the
    original, unconstrained value are reported separately.
    """
    if len(initial) < 3 or len(targets) != 2:
        raise ValueError("two boundary poses, at least one interior, and two votes required")
    d = delta(targets[0], targets[1])*.5
    target = targets[0] @ motion(d[:3], d[3:])
    current = initial[-1]
    correction = delta(current, target)
    poses = [initial[0].copy()]
    for j, T in enumerate(initial[1:-1], 1):
        xi = correction*(j/(len(initial)-1))
        local = motion(xi[:3], xi[3:])
        poses.append(current @ local @ np.linalg.solve(current, T))
    poses.append(target)
    cost, r, J = system(poses, edges)
    start, count, damping = cost, 0, .001
    for _ in range(steps):
        free = J[:, :-6]
        H = free.T @ free
        d = spsolve(H+diags(damping*np.maximum(1., H.diagonal())), -(free.T @ r))
        if not np.isfinite(d).all() or np.max(np.abs(d)) < 1.e-7:
            break
        test = [poses[0]]
        for T, x in zip(poses[1:-1], d.reshape(-1, 6), strict=True):
            test.append(T @ motion(x[:3], x[3:]))
        test.append(target)
        new, a, b = system(test, edges)
        if new < cost:
            poses, cost, r, J = test, new, a, b
            damping = max(1.e-8, damping*.3)
            count += 1
        else:
            damping *= 10.
    jumps = [change(np.linalg.solve(a, b), np.linalg.solve(c, d))
             for a, b, c, d in zip(initial, initial[1:], poses, poses[1:])]
    mm, rad = np.max(jumps, axis=0)
    return poses, dict(initial_cost=start, final_cost=cost, solved=count,
                       max_edge_mm=mm*1000, max_edge_deg=np.degrees(rad))
