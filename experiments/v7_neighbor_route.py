"""Only the input neighborhood changes. Hold weights, initial field, 18 times and output interfaces fixed."""
import sys
import os
import json
import torch
from unittest.mock import patch
from experiments import v7_real_route as original
from experiments.v7_neighborhood import load,SCENES,STAGE,ROOT,MODES,emit,verify_group
from experiments.v7_real_grid import ARMS,ACTORS,SEEDS,stage as sparse
from experiments.v7_map import score,queue


def stage(j):
    assert j in SEEDS
    return "neighbors_route_"+str(j)


def counts(j):
    rows=[]
    for m in MODES:
        for s in SCENES:
            for label,name in (("sparse",sparse(j)),("all",stage(j))):
                d=ROOT/name/m/"maps"/s
                table={q["arm"]:q for q in json.loads((d/"sealed.json").read_text())}
                assert tuple(table)==ARMS
                for key in ACTORS:
                    for part in ("full","safe"):
                        q=table[key+"_"+part]
                        a=table[key+"_empty"]
                        rows.append(dict(scene=s,mode=m,bank=label,arm=q["arm"],lower=q["less"],
                              raise_peak=q["more"],born=q["born"],identical=int(q["field"]==a["field"])))
    return rows


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    tag=stage(j)
    if len(sys.argv)>2:
        op,s,m=sys.argv[2:]
        assert s in SCENES and m in MODES
        if op=="build":
            with patch.multiple(original,stage=stage,load=load):
                original.build(s,m,j)
        else:
            assert op=="score"
            score(tag,s,m,ARMS)
    else:
        verify_group(ROOT,STAGE,10)
        verify_group(ROOT,sparse(j),36)
        queue(tag,"v7_neighbor_route",ARMS,scenes=SCENES,workers=3,arguments=(str(j),))
        emit.save(tag+"_changes",counts(j))
