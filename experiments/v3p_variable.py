"""Run the new competition rules on the same private corridor source packets."""
import sys
from experiments import v3p_flex as flex
from experiments.v3p_board import build
from experiments.v3p_stream import model


if __name__=='__main__':
    n=int(sys.argv[1])
    build(n,flex.NAMES,(),'variable_decisions',model,flex.PARENTS.__getitem__,flex)
    from experiments.v3o_render import score,metric
    net=metric()
    for name in flex.NAMES:score(n,name,net,reference='surface')
