"""Re-use the independent integrator, map construction and exact first-panel evaluation code."""
from unittest.mock import patch
import sys
import cv2
import torch
from experiments import eth_rebuild as trial
from experiments.eth_reverse import KEYS,TARGET
from experiments.eth_data import PUB,read,publish
from experiments.eth_bridge import STRESS
from experiments import eth_maps as maps


def collect():
    output = []
    for s in STRESS:
        metadata = {q["lane"]:q for q in read(TARGET/(s+"_poses.csv"))}
        for key in ("adjusted",*KEYS):
            folder = PUB/"recovery"/key if key=="adjusted" else TARGET/key
            if trial.identical(s,key):
                folder = PUB
            values = read(folder/(s+"_sensor_quality.csv"))
            assert len(values) in (10,11)
            control = metadata[key]
            assert all(q["sensor"]==control["sensor"] and q["track"]==control["track"] for q in values)
            assert {q["written"] for q in values}=={control["written"]}
            for arm in ("direct","attention","pool","external","go"):
                group = [q for q in values if q["arm"].split("_")[0]==arm]
                if not group:
                    assert arm=="go" and read(folder/f"{s}_sensor_attempts.csv")[-1]["accepted"]=="0"
                    continue
                assert len(group)==(3 if arm in maps.KINDS else 1)
                h = group[0]
                output.append(dict(scene=s,lane=key,arm=arm,variant=h["condition"],
                    **{k:h[k] for k in ("written","views","valid","missing_ref","track","sensor")},
                    **{k:maps.measure_mean(group,k) for k in (*maps.SUMMARY,"bytes")}))
        assert metadata["adjusted"]["sensor"]==metadata["common"]["sensor"]
        assert metadata["extended"]["sensor"]==metadata["relaxed"]["sensor"]
        assert len({q["valid"] for q in output if q["scene"]==s})==1
    publish(TARGET,"comparison",output)
    print("complete",len(output),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        s,k = sys.argv[1:3]
        assert s in STRESS and k in KEYS
        torch.cuda.set_per_process_memory_fraction(.09)
        with patch.multiple(trial,LANES=KEYS,TARGET=TARGET):
            for phase in ("baseline","build","score"):
                trial.evaluate(s,k,phase)
