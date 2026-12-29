"""Read changes of the map and the pose separately on all three private folds, including lost views."""
import sys
import os
from experiments.v7_prior_pose import FOLDS
from experiments.v7_pose_table import paired,frozen
from experiments.v7_relocate import saved
from experiments import v7_private_go as external,v7_rebuild_pose as rebuild
from experiments.v7_map import ROOT,read,run,emit
from experiments.v5_summary import verify_group


def score(fold,mode):
    s="lap"+str(fold)
    P=saved(fold)
    fixed=frozen(s)
    methods=dict(protected=fixed)
    if mode=="rebuilt":
        rebuild.check(fold)
        for key in rebuild.ARMS:
            folder=rebuild.HOME/s/key
            methods[key+"_seed"]=folder/"initial.sgx"
            methods[key+"_net"]=folder/"field.sgx"
        poses=("identity","full")
    elif mode=="external":
        for level in external.LEVELS:
            p=external.artifact(s,level)
            if p is not None:
                methods["go_"+level]=p
        poses=("identity","full","witness")
    else:
        raise ValueError(mode)
    choices=[(a+"_"+u,p,P[u])for u in poses for a,p in methods.items()]
    rows=paired(fold,choices)
    emit.save(f"pose_{mode}_{fold}",rows)


if __name__=="__main__":
    os.umask(0o077)
    mode=sys.argv[1]
    if len(sys.argv)==3:
        score(int(sys.argv[2]),mode)
    else:
        verify_group(ROOT,"pose_service",3)
        if mode=="rebuilt":
            verify_group(ROOT,"write_pose",3)
        else:
            assert mode=="external"
            verify_group(ROOT,"corridor_external",6)
            external.receipts()
        tasks={str(n):(set(),"v7_cross_pose",[mode,str(n)],[f"results/pose_{mode}_{n}.csv"])for n in FOLDS}
        run("pose_"+mode,tasks,2)
        emit.save("pose_"+mode,[r for n in FOLDS for r in read(ROOT/f"results/pose_{mode}_{n}.csv")])
