"""Public-table-only verification of the neural cold clocks and component observations."""
import csv
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch
from experiments import v3ag_audit as audit

ARMS = ("go","joint","plain","compact")
COMPONENTS = ("load_s","factor_s","decide_s","last_s","other_s","track_s")


def verify(folder,mode):
    with patch.multiple(audit,ROOT=folder,ARMS=ARMS):
        paired = audit.check(mode)
    def records(table):
        with (folder/f"{mode}_{table}.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    got, fees = records("scores"),records("network")
    assert len(got)==48 and len(fees)==24
    networks = {}
    for method in ("joint","plain"):
        rows = []
        for s in audit.SCENES:
            for rep in range(3):
                def one(data):
                    q, = [v for v in data if (v["scene"],v["arm"],int(v["rep"]))==(s,method,rep)]
                    return q
                obs,extra = one(got),one(fees)
                for k in ("camera","sensor","map_id","writes","points"):
                    assert obs[k]==extra[k]
                assert int(extra["bytes"])==int(obs["output_bytes"])==int(extra["points"])*16+72
                assert extra["checkpoint"]==obs["params"] and extra["applied"]==extra["optical_cameras"]
                assert extra["kind"]==method and int(extra["born"])<=int(extra["proposed"])<=int(extra["reserve"])
                assert int(extra["pose_bytes"])==128+int(extra["writes"])*64
                total = float(obs["process_s"])
                parts = {k:float(obs.get(k,extra.get(k))) for k in COMPONENTS}
                gap = total-sum(parts.values())
                assert gap>=-1.e-7 and abs(float(obs["map_s"])-float(extra["prepared_s"])-parts["other_s"])<1.e-7
                rows.append(dict(scene=s,process_s=total,**parts,gap_s=gap))
        assert len(set(q["params"] for q in got if q["arm"]==method))==1
        names = (*COMPONENTS,"gap_s")
        # Median of complete process time per scene identifies one actual run.
        # Components are drawn from that very run, never medians added independently.
        selected = []
        for s in audit.SCENES:
            group = [q for q in rows if q["scene"]==s]
            v = median(q["process_s"] for q in group)
            selected.append(next(q for q in group if q["process_s"]==v))
        total = sum(q["process_s"] for q in selected)
        costs = {k:sum(q[k] for q in selected) for k in names}
        assert abs(total-sum(costs.values()))<1.e-6
        networks[method] = dict(process_s=total,**costs,percent={k:100*v/total for k,v in costs.items()})
    return dict(**paired,neural=networks)


if __name__=="__main__":
    assert __debug__
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3aq/clock/first"
    print(json.dumps({m:verify(root,m) for m in ("fixed","raw")},indent=2,allow_nan=False))
