"""Holdout propagation of the extra two same-pool policies."""
import sys
from experiments.v3p_board import build
from experiments.v3p_refit import NAMES,weights


def run(fold):
    build(fold,NAMES,(),'revisit_decisions',weights,lambda s:s)
    from experiments.v3o_render import score,metric
    net=metric()
    for name in NAMES:score(fold,name,net,reference='surface')


if __name__=='__main__':run(int(sys.argv[1]))
