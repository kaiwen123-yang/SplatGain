"""One pair of readout workers per fold. No RGB from the private corridor is published."""
import sys
from experiments.v3o_render import metric,score
from splatgain.v3q_policy import NAMES,LIMITED


def run(n,slot):
    net=metric()
    for a in [*NAMES,*['limit_'+x for x in LIMITED]][slot::2]:
        score(n,a,net,reference='coupled')


if __name__=='__main__':run(*map(int,sys.argv[1].split('_')))
