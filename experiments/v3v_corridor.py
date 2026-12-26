"""Use the frozen corridor runner with the new price provider. No edits to the raw packs."""
from unittest.mock import patch
import sys

import torch
import numpy as np
from experiments import v3u_board as board
from experiments import v3u_corridor as measure
from experiments.v3v_train import load, read, PUB, encode, choose

ARMS = ("anchor","vjoint","vpool","vflat")
TAGS = [prefix+a for prefix in ("","limit_") for a in ARMS[1:]]
DEST = PUB/"corridor"
ORIGINAL = board.decide


def choice(p,net,now,mid,w,guard,arm,*,shared):
    if arm=="anchor":
        return ORIGINAL(p,None,now,mid,w,guard,arm,shared=shared)
    (plans,eligible),pars,_,_,support,links = shared
    observations = {k:x[None].cuda() for k,x in encode(p,shared).items()}
    scores,_ = net(observations)
    top,j = choose(scores,observations["eligible"],arm)
    j = int(j)
    assert bool(eligible[j]) and torch.isfinite(scores).all()
    return plans[j],pars[j],j,float(top),int((support.sum(1)>0).sum()),int((plans[j]!=plans[0]).sum()),plans[0],int((links>0).sum())


def build(n):
    d = board.OUT / str(n)
    if (d/"decisions.csv").exists():
        assert [r["arm"] for r in read(d/"decisions.csv")] == list(ARMS)
        return
    from experiments.v3v_resume import require_ledger
    require_ledger(n)
    models = {}
    def network(a,seed):
        assert seed==11 and a in ARMS[1:]
        models[a]=load(a,seed)
        return models[a][0]
    def weight(a,seed):
        assert seed==11
        return "direct" if a=="anchor" else models[a][1]
    # Scope the provider only to this call. The original anchor is replayed
    # and checked, action by action, in exactly the v3u implementation.
    with patch.multiple(board,decide=choice,load=network,weight=weight):
        board.build(n,arms=ARMS,limited=ARMS)


def score(which):
    DEST.mkdir(exist_ok=True)
    with patch.multiple(measure,NEW=TAGS,NAMES=ARMS,PUB=DEST):
        if which == "collect":
            measure.collect()
        else:
            measure.evaluate(int(which))


if __name__=="__main__":
    if sys.argv[1]=="build":
        build(int(sys.argv[2]))
    else:
        score(sys.argv[1])
