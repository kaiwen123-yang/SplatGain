"""Reuse the exact same guard and scoring path for the third mixed training cycle."""
import os
import sys
from unittest.mock import patch
from experiments import v7_protect as guard,v7_choice as learned
from experiments.v7_map import ROOT,score,queue
from experiments.v5_summary import verify_group

STAGE="actionmap"
SWITCHES=guard.SWITCHES+("nochoice","uniform")
ARMS=guard.BASE+SWITCHES+guard.ARMS[len(guard.BASE)+len(guard.SWITCHES):]


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            with patch.multiple(guard,STAGE=STAGE,SWITCHES=SWITCHES,ARMS=ARMS,load=learned.load,restore=learned.restore):
                guard.build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"choice",26)
        queue(STAGE,"v7_actionmap",ARMS)
