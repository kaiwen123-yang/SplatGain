"""Deliver the exact graph model through the same optical controls as the fourth batch."""
import os
import sys
from functools import partial
from unittest.mock import patch
from experiments import v7_world as protocol
from experiments.v7_graph import restore
from experiments.v7_map import ROOT,queue,score
from experiments.v5_summary import verify_group

STAGES={"graph":"visible","scaled":"rescaled","relative":"relgraph"}


if __name__=="__main__":
    os.umask(0o077)
    tag=sys.argv[1]
    stage=STAGES[tag]
    if len(sys.argv)==2:
        verify_group(ROOT,tag,26)
        queue(stage,"v7_visible",protocol.ARMS,workers=5,arguments=(tag,))
    else:
        task,s,m=sys.argv[2:]
        if task=="build":
            with patch.multiple(protocol,STAGE=stage,restore=partial(restore,tag)):
                protocol.build(s,m)
        else:
            score(stage,s,m,protocol.ARMS)
