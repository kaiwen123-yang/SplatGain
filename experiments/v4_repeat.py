"""Independent execution root for the reduced GPU-resident camera attachment."""
import os
import sys
from experiments import v4_clock as clock
from experiments.v4_queue import run
from experiments.v4_audit import close_stage
from experiments.v4_sources import ROOT,TUM

def main():
    repeat=ROOT/"repeat"
    for n in ("log","receipts","results","run"):
        (repeat/n).mkdir(parents=True,exist_ok=True)
    clock.BIN=ROOT/"native/lean"
    clock.STORE=repeat/"time"
    import experiments.v4_controls as controls
    controls.ROOT=repeat
    # Reuse input fingerprints only, never previous timings.
    clock.ROOT=repeat
    frozen=repeat/"run/native1"
    if not frozen.exists():
        frozen.symlink_to(ROOT/"run/native1",target_is_directory=True)
    assert frozen.samefile(ROOT/"run/native1")
    if sys.argv[1:]==["measure"]:
        clock.measure()
        return
    if sys.argv[1:]:
        clock.score(sys.argv[1])
        return
    import experiments.v4_queue as schedule
    schedule.ROOT=repeat
    tasks={"measure":(set(),"v4_repeat",["measure"],["results/clock.csv"])}
    for s in TUM:
        tasks[s]=({"measure"},"v4_repeat",[s],["results/timed_"+s+".csv"])
    run("paired",tasks,4)
    os.environ["SG_RUN"]=str(repeat)
    close_stage("paired")


if __name__=="__main__":
    main()
