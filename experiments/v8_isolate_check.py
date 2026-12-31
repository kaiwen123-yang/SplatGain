"""Count the paired differences on the common proposal set, including numerical repetition."""
from itertools import product
from statistics import mean

from experiments.v8_check import HERE,ROOT,index,table
from experiments.v8_ray_check import KINDS,SEEDS,check
from experiments.v8_cost_check import TUM,QUALITY,LOWER

STAGES=("raw","guarded")
TESTS=("nobias","misplace","swap","fixed","mute","independent","repeat")
NAMES=("separate","analytic",*(k+"_"+n for n,k in product(SEEDS,KINDS)),*TESTS)


def verify():
    written=index(table(HERE/"isolate_write.csv"),"scene stage arm",[TUM,STAGES,NAMES])
    rows=index(table(HERE/"isolate_score.csv"),"scene stage arm",[TUM,STAGES,("compact",*NAMES)])
    priors={v["scene"]:v for v in table(ROOT/"v6/direct_pair.csv")if v["arm"]=="compact"}
    measured={v["scene"]:v for v in table(HERE/"complete.csv")if v["arm"]=="joint" and v["rep"]=="0"}
    for s,stage in product(TUM,STAGES):
        subset={(s,k):{a:b for a,b in rows[s,stage,k].items()if a!="stage"}for k in ("compact",*NAMES)}
        check(subset,s,("compact",*NAMES),priors[s])
        ref=written[s,stage,"separate"]
        assert ref["groups"]==measured[s]["groups"] and ref["size"]==measured[s]["size"]
        assert ref["frames"]==measured[s]["writes"]
        assert int(ref["size"])==148+20*(int(ref["old"])+int(ref["new"]))
        for k in NAMES:
            rec=written[s,stage,k]
            assert all(rec[f]==ref[f] for f in ("size","groups","old","new","frames"))
            for bank,col in product(("old","new"),("xyz_1mm","optical","color")):
                value=int(rec[bank+"_"+col])
                assert 0<=value<=int(rec[bank]) and (k!="separate" or value==0)
            v=rows[s,stage,k]
            assert int(v["ok10"])-int(rows[s,stage,"separate"]["ok10"])==int(v["vs_fix"])-int(v["vs_break"])
    return rows


def paired(rows,stage,against,key):
    seeds=("11",)if against in TESTS else SEEDS
    def change(s,n):
        name=against+"_"+n if against in KINDS else against
        return float(rows[s,stage,"joint_"+n][key])-float(rows[s,stage,name][key])
    by_scene=[mean(change(s,n)for n in seeds)for s in TUM]
    drops=[mean([v for i,v in enumerate(by_scene)if i!=j])for j in range(len(by_scene))]
    return mean(by_scene),min(drops),max(drops),sum(((-v if key in LOWER else v)>0)for v in by_scene)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    rows=verify()
    print("joint minus control in",*QUALITY)
    for stage in STAGES:
        for against in ("separate","analytic","pool","plain","outer",*TESTS):
            values=[paired(rows,stage,against,k)for k in QUALITY]
            print(stage,against,*[round(v[0],7)for v in values],"10cm omitted",
                  *(round(v,7)for v in values[0][1:]))


if __name__=="__main__":
    main()
