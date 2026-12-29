"""Corrected entry for all N revisit runs. Reuse sealed writers and count only the main batch reads."""
import json
import os
import sys
import torch
from unittest.mock import patch
from experiments import v7_map,v7_counter_visit as original,v5_score
from experiments.v7_counter_visit_check import ARMS,ACTORS,SCENES,stage
from experiments.v5_summary import verify_group


def evaluate(s,m,j):
    native=v5_score.score_batch
    def score(key,scene,mode,names):
        paired=v5_score.score_batch
        calls=0
        probes=0
        def main_or_probe(cloud,ctx,cnn,baseline):
            nonlocal calls,probes
            # v5_score re-renders the first compact frame alone with its own
            # fresh baseline. Keep every consistency check, without advancing
            # the main batch or overwriting its retained pixel masks.
            if baseline is None and calls==1:
                assert len(ctx[0])==1 and probes==0
                probes+=1
                return native(cloud,ctx,cnn,None)
            calls+=1
            return paired(cloud,ctx,cnn,baseline)
        with patch.object(v5_score,"score_batch",main_or_probe):
            v7_map.score(key,scene,mode,names)
        assert calls>0 and calls%(len(names)+1)==0
        print("main",calls,"independent first-frame checks",probes,flush=True)
    with patch.object(original,"score",score):
        original.evaluate(s,m,j)


def queue(j):
    key=stage(j)
    book=v7_map.ROOT/"receipts"
    receipt=book/(key+".json")
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous["failed"]:
            path=book/(key+"_first.json")
            if not path.exists():
                with path.open("xb")as f:
                    f.write(receipt.read_bytes())
            assert path.read_bytes()==receipt.read_bytes()
            assert all(n.startswith("score_")for n in previous["failed"])
    verify_group(v7_map.ROOT,"all_neighbors",10)
    verify_group(v7_map.ROOT,f"countervalue_{j}",len(ACTORS))
    def replay(tag,jobs,workers):
        # Only score job signatures use the new source. Original creation
        # commands, dependency digests and writer receipts must still match.
        redirected={n:(deps,"v7_counter_panel"if n.startswith("score_")else module,args,files)
                    for n,(deps,module,args,files)in jobs.items()}
        return run(tag,redirected,workers)
    run=v7_map.run
    with patch.object(v7_map,"run",replay):
        v7_map.queue(key,"v7_counter_visit",ARMS,scenes=SCENES,workers=3,arguments=(str(j),))
    v7_map.emit.save(key+"_changes",original.summaries(j))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    if len(sys.argv)==2:
        queue(j)
    else:
        action,s,m=sys.argv[2:]
        assert action=="score"and s in SCENES and m in v7_map.MODES
        evaluate(s,m,j)
