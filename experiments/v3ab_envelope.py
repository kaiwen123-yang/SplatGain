"""Compute reproducible sensitivity bounds on existing measurements. No hardware extrapolation."""
from statistics import mean,median
from pathlib import Path

from experiments.v3h_stream_report import read,publish

PUB = Path(__file__).resolve().parents[1]/"results/v3ab"
SCENES = ("1_desk","1_desk2","1_xyz","1_room")


def sensitivity(external,candidate,target=10.):
    if min(external,candidate)<=0. or target<=1.:
        raise ValueError("invalid clock or threshold")
    return (external-target*candidate)/(target-1.)


def run():
    graph = [q for q in read(PUB.parent/"v3v/graph.csv") if q["scene"] in SCENES]
    assert len(graph)==4 and sum(int(q["writes"]) for q in graph)==399
    spent = [sum(float(q[k]) for q in graph) for k in ("feature_s","match_s","solve_s")]
    metrics,rounds,rows = [],[],[]
    for batch in ("timed","repeated"):
        table = read(PUB/f"clock_{batch}_per_field.csv")
        assert len(table)==84
        for scene in SCENES:
            g = [x for x in table if x["scene"]==scene]
            assert all(len({r[k] for r in g})==1 for k in ("sensor","track","writes","valid","views"))
            for rep in ("0","1","2"):
                pair = [x for x in g if x["round"]==rep and x["arm"] in ("native4once","go")]
                a, = [x for x in pair if x["arm"]=="native4once"]
                b, = [x for x in pair if x["arm"]=="go"]
                assert len(pair)==2
                rows.append(dict(batch=batch,scene=scene,rep=rep,own=float(a["process_s"]),
                           reference=float(b["process_s"]),ratio=float(b["process_s"])/float(a["process_s"]),
                           colocated=max(int(r["other_contexts"]) for r in pair)))
        for rep in ("0","1","2"):
            r = [q for q in rows if q["batch"]==batch and q["rep"]==rep]
            assert len(r)==4
            small,large = [sum(q[k] for q in r) for k in ("own","reference")]
            rounds.append(dict(batch=batch,rep=rep,own=small,reference=large,ratio=large/small,
                   paired_scenes_shared=sum(q["colocated"]>0 for q in r),
                   all_processes_shared=sum(int(q["other_contexts"])>0 for q in table if q["round"]==rep)))
        def cost(arm,how=median):
            return sum(how(float(q["process_s"]) for q in table if q["arm"]==arm and q["scene"]==s)
                       for s in SCENES)
        ext,ours = cost("go"),cost("native4once")
        metrics.append(dict(batch=batch,own_s=ours,baseline_s=ext,ratio=ext/ours,same_solver_ratio=cost("python4once")/ours,
                       worst_observed_combination=cost("go",min)/cost("native4once",max),
                       allowed_shared_s=sensitivity(ext,ours),graph_sum_s=sum(spent),features_s=spent[0],
                       links_s=spent[1],graph_fit_s=spent[2],historical_serial_example=(ext+sum(spent))/(ours+sum(spent))))
    for key,result in (("clock_sensitivity",metrics),("clock_rounds",rounds),("clock_contrast",rows)):
        publish(PUB,key,result)


if __name__=="__main__":
    run()
