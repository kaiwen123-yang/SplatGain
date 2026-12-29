"""Inference can run without the auxiliary teacher, using the same packet and code as N."""
import sys
from unittest.mock import patch
from experiments import v7_counter_field as source
from experiments.v7_executed import verify,restore,MODES
from experiments.v7_executed_grid import ACTORS,ARMS,stage
from experiments.v7_field_runner import launch


if __name__=="__main__":
    j=int(sys.argv[1])
    assert ACTORS==MODES
    if len(sys.argv)==2:
        source.verify_group(source.ROOT,f"executed_{j}",len(ACTORS))
        for k in ACTORS:
            verify(k,j)
    with patch.multiple(source,ARMS=ARMS,ACTORS=ACTORS,stage=stage,restore=restore):
        launch("v7_executed_field",stage(j),ARMS,lambda s:source.build(s,j),
               f"interaction_field_{j}",parameters=(str(j),))
