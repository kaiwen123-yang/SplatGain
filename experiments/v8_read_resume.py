"""Read every original timing and replay the checks skipped by the stdout size error."""
from itertools import product
import json
import os
import sys
from experiments.v8_read_cost import ROOT,HOME,ORDER,REPS,read,save,sha,path,run,rotation
from experiments.v8_overview import module_hash

ORIGINAL="6f0756a54105a69155c06ba723db4b7a2e77fb07"


def accept():
    rec=ROOT/"receipts"
    assert (rec/"read_cost.exit").read_text().strip()=="1"
    group=json.loads((rec/"read_cost.json").read_text())
    assert group["failed"]==dict(clock="",**{a:"blocked"for a in ORDER})
    first=rec/"read_cost_cameras.json"
    assert group["done"]=={"cameras":sha(first)}
    receipt=json.loads(first.read_text())
    assert receipt["commit"]==ORIGINAL and receipt["exit"]==0
    assert receipt["inputs"]["source"]==module_hash(ORIGINAL,"experiments.v8_read_cost")
    assert receipt["outputs"]=={"reading/cameras.npz":sha(HOME/"cameras.npz")}
    log,=(ROOT/"log").glob("read_cost_clock_*.log")
    lines=iter(log.read_text().splitlines())
    def values(key):
        return iter(read(ROOT/f"results/{key}.csv"))
    process=values("read_process")
    calls=values("read_calls")
    fields={(v["scene"],v["arm"],int(v["rep"])):v["map_id"]for v in values("color_clock")}
    assert len(fields)==160
    count=0
    for r in REPS:
        scenes,methods=rotation(r)
        for arm in methods:
            label=HOME/f"{r}_{arm}"
            assert label.with_suffix(".log").read_bytes()==b""
            rows=json.loads(label.with_suffix(".json").read_text())
            assert next(lines)==f"read start {arm} {r}"
            for i,(scene,v)in enumerate(zip(scenes,rows,strict=True)):
                u=next(process)
                assert (v["scene"],v["arm"],v["rep"])==(scene,arm,r)
                assert (u["scene"],u["arm"],int(u["rep"]),int(u["position"]))==(scene,arm,r,i)
                assert all(float(u[k])==v[k]for k in ("read_s","first_delivered","views"))
                assert v["field"]==fields[scene,arm,r]==sha(path(scene,arm,r))
                for phase in ("first","repeat"):
                    assert len(v[phase])==v["views"]
                    for j,t in enumerate(v[phase]):
                        c=next(calls)
                        assert (c["scene"],c["arm"],int(c["rep"]),c["phase"],int(c["index"]),int(c["ns"]))==(
                            scene,arm,r,phase,j,t)
                        count+=1
            assert next(lines).split()==["read","verified",arm,str(r),u["process_s"],u["foreign"],u["unknown"]]
    assert count==6480 and not list(process)and not list(calls)
    assert list(lines)==["read_process 160","read_calls 6480"]
    print("reconciled 40 empty stdout files, 40 run records, 160 fields and",count,"calls")


def queue():
    files=[f"reading/{r}_{a}.json"for r,a in product(REPS,ORDER)]
    names=["results/read_process.csv","results/read_calls.csv","reading/cameras.npz"]
    jobs={"records":(set(),"v8_read_resume",["accept"],files+names)}
    jobs.update({a:({"records"},"v8_read_cost",["audit",a],[f"results/read_verified_{a}.csv"])for a in ORDER})
    jobs["join"]=(set(ORDER),"v8_read_resume",["join"],["results/read_verified.csv"])
    run("read_resume",jobs,3)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["accept"]:
        accept()
    elif sys.argv[1:]==["join"]:
        save("read_verified",[q for a in ORDER for q in read(ROOT/f"results/read_verified_{a}.csv")])
    elif len(sys.argv)==1:
        queue()
    else:
        raise ValueError("unexpected recovery option")
