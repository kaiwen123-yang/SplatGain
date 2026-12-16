"""Same-budget routing with separated admission and action selection."""
import numpy as np
import torch

from .callvalue import route
from .selection import conflict,initial
from .opportunity import pick


def choose_sites(x,pred,radius,counts,points,price,seed,index,gates,upper):
    active = np.flatnonzero(counts>0)
    orders = {}
    for kind,m in gates.items():
        v = m(torch.from_numpy(x),torch.from_numpy(pred),torch.from_numpy(radius.astype(np.float32))).detach().numpy()
        orders[kind] = route(v,counts,points,price)
        if kind=="joint":
            forecast = v
    for tag in ("own","early","end","robust"):
        orders[tag] = route(forecast,counts,points,price,tag)
    orders["no_price"] = route(forecast,counts,points,price,price=0.)
    orders["discount"] = route(forecast,counts,points,price,price=.0025)
    utility = (forecast[:,0,:,0]-forecast[:,0,:,1]).mean(1)
    k4 = int(np.ceil(.25*len(active)))
    orders["fixed"] = np.sort(active[np.argsort(-utility[active],kind="stable")[:k4]])
    orders["fixed_random"] = np.sort(np.random.default_rng(np.random.SeedSequence([seed,index,2056])).choice(
        active,k4,replace=False))
    orders["fixed_conflict"] = np.sort(active[np.argsort(-conflict(x)[active],kind="stable")[:k4]])
    orders["no_price_random"] = np.sort(np.random.default_rng(np.random.SeedSequence([seed,index,2056])).choice(
        active,len(orders["no_price"]),replace=False))
    selected = orders["joint"]
    k = len(selected)
    gap = initial(pred,counts)[1]
    orders["random"] = np.sort(np.random.default_rng(np.random.SeedSequence([seed,index,2056])).choice(
        active,k,replace=False))
    orders["conflict"] = np.sort(active[np.argsort(-conflict(x)[active],kind="stable")[:k]])
    orders["gap"] = np.sort(active[np.argsort(gap[active],kind="stable")[:k]])
    orders["full"] = active
    orders["base"] = np.array([],dtype=int)
    if upper is not None:
        v = upper(torch.from_numpy(x),torch.from_numpy(pred)).detach().numpy()
        orders["regret"] = np.sort(active[np.argsort(-v[active,:2].mean(1),kind="stable")[:k]])
        orders["fixed_regret"] = np.sort(active[np.argsort(-v[active,:2].mean(1),kind="stable")[:k4]])
    return orders,forecast


def project(actions,r):
    result = actions.copy()
    result[(r>.050)|((r>.025)&(actions!=6))] = 0
    return result
