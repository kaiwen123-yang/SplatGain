"""Eight additional sensor-to-file pairs, counterbalanced for scene and system order."""
import fcntl
import os
import sys
from unittest.mock import patch
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run
from experiments.v4_sources import read
from experiments import v8_deployment as deployed
from experiments import v8_budget as raw

OUT=ROOT/"validation"
REPS=tuple(range(8))
ORDER=("go","odds")
MODES={"odds":deployed.MODES["odds"]}


def rotation(j):
    start=j%4
    scenes=raw.TUM[start:]+raw.TUM[:start]
    return scenes,ORDER if (j+j//4)%2==0 else ORDER[::-1]


def request(j,name,scenes):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_validation","external",str(j)]
    return deployed.command(name,scenes,raw.directory(j,name))


def queue():
    deployed.binaries()
    for tag in ("deployment","depth_modes","protected_public","stable_maps"):
        assert (ROOT/"receipts"/(tag+".exit")).read_text().strip()=="0"
    assert len({(rotation(j)[0][0],rotation(j)[1][0])for j in REPS})==8
    jobs={"time":(set(),"v8_validation",["measure"],["results/validation.csv"])}
    for s in raw.TUM:
        jobs[s]=({"time"},"v8_validation",["score",s],[f"results/validation_score_{s}.csv"])
    run("validation",jobs,4)
    save("validation_score",[r for s in raw.TUM for r in read(ROOT/f"results/validation_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,REPS=REPS,ORDER=ORDER,MODES=MODES,RESULT="validation",
                        request=request,verify=deployed.verify,profile=deployed.monitor):
        if not sys.argv[1:]:
            queue()
        elif sys.argv[1]=="measure":
            with (ROOT/"log"/"meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure(rotation=rotation)
        elif sys.argv[1]=="external":
            j=int(sys.argv[2])
            raw.cold.OUT=OUT
            # worker rotates by j when j<4. For subsequent repeats its own slicing is an identity.
            if j>=4:
                raw.cold.TUM=rotation(j)[0]
            raw.cold.worker("go",j)
        elif sys.argv[1]=="score":
            raw.score(sys.argv[2])
        else:
            raise ValueError("unknown phase")
