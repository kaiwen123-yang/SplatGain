"""Offline validation of the diagnostic camera changes, keeping the first evaluation fixed."""
import math
from statistics import mean
from experiments.v8_check import HERE,table,index
from experiments.v8_transfer_check import SITES,verify,CONFIGS
from experiments.v8_cost_check import QUALITY

MODES=("first","rigid","previous","writing")
FIELDS=("compact","separate","odds_11","go")


def audit():
    frozen,_=verify()
    pose=index(table(HERE/"transfer_pose.csv"),"scene",[SITES])
    values=index(table(HERE/"transfer_read.csv"),"scene camera arm",[SITES,MODES,FIELDS])
    for (s,),v in pose.items():
        assert 0<int(v["pairs"])<int(v["matched"])<=int(v["writes"])
        assert .70<=float(v["relative_seconds"])<=1.30
        assert float(v["rigid_rms_m"])<=float(v["first_rms_m"])+1.e-7
        assert all(math.isfinite(float(x))for k,x in v.items()if k!="scene")
    for (s,mode,name),v in values.items():
        ref=frozen[s,name]
        if mode=="first":
            assert all(v[k]==ref[k]for k in ("lost","views","valid","ok10","ok2","sse","miss","close","distant"))
        if mode=="writing":
            assert v["views"]==pose[s,]["writes"]and int(v["lost"])==0
        else:
            assert all(v[k]==ref[k]for k in ("lost","views","valid","channels"))
        assert int(v["valid"])==sum(int(v[k])for k in ("ok10","close","distant","miss"))
        assert abs(float(v["psnr"])-10*math.log10(255**2*int(v["channels"])/int(v["sse"])))<1.e-8
        for k in ("ok10","ok2","miss","close","distant"):
            assert abs(float(v[k+"_pct"])-100*int(v[k])/int(v["valid"]))<1.e-8
    return pose,values


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    pose,data=audit()
    print("checked",len(pose),"trajectories and",len(data),"fixed-map reads")
    for group,sites in CONFIGS.items():
        for mode in MODES:
            for a in ("odds_11","go"):
                print(group,mode,a,*(round(mean(float(data[s,mode,a][k])for s in sites),5)for k in QUALITY))
