"""The same readout as v3o, but the pixel reference is its fixed surface map."""
import sys,os
from pathlib import Path
from experiments.v3p_board import ARMS,LIMITED
from experiments.v3o_render import score,metric


def main(n,slot):
    net=metric()
    jobs=list(ARMS)+['limit_'+k for k in LIMITED]
    for tag in jobs[slot::2]:
        score(n,tag,net,reference='surface')


if __name__=='__main__':main(*map(int,sys.argv[1].split('_')))
