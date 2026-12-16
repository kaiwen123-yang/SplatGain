"""Optional limited support for the online learner; rendering still uses all rows."""
import numpy as np
import torch

from .v3_learn_data import packed, choose, visibility, tensor
from .anisotropic import Gaussians


def recent_packet(previous, state, view, sites, count):
    """Use rows actually seen in the last count writes, including all births.

    This changes candidate and visibility support, so cannot by itself establish
    an efficiency win for an unchanged neural operator.
    """
    if not 1<=count<=state.horizon:
        raise ValueError('active support outside history')
    recent=state.history[-count:]
    idx=np.flatnonzero(state.seen>=recent[0].key)
    if len(idx)<sites:
        raise ValueError('insufficient active support')
    m=state.model
    fields=Gaussians(**{k:v[idx] for k,v in vars(m.field).items()})
    p=packed(fields)
    n_old=len(previous.uid)
    local=choose(p,view,int(np.searchsorted(idx,n_old)),sites)
    rows=idx[local]
    n=m.counts[rows]
    born=rows>=n_old
    seen=state.seen[rows]==state.key
    meta=tensor(np.stack((born,np.log1p(n),seen/n),1))
    return dict(p=p[local],ids=torch.from_numpy(rows),meta=meta,
                cur=visibility(p,local,view),old=visibility(p,local,state.history[-2].frame)),len(idx)
