"""Check the delivered public NPZ replay and all independent frame readers."""
from statistics import mean
from experiments.v8_check import HERE,ROOT,table,index
from experiments.v8_ray_check import check
from experiments.v8_cost_check import TUM


def verify():
    sources=index(table(HERE/"prefetch_public.csv"),"scene",[TUM])
    arms=("compact","separate","ahead")
    scores=index(table(HERE/"prefetch_replay.csv"),"scene arm",[TUM,arms])
    clock=index(table(HERE/"prefetch_clock_score.csv"),"scene arm")
    refs={v["scene"]:v for v in table(ROOT/"v6/direct_pair.csv")if v["arm"]=="compact"}
    assert sum(int(v["writes"])for v in sources.values())==418
    assert sum(int(v["size"])for v in sources.values())==13948872
    assert sum(int(scores[s,"ahead"]["views"])for s in TUM)==81
    for s in TUM:
        r=sources[s,]
        assert len(r["field"])==64 and int(r["covered"])>0
        assert r["same_depth"]=="1"and r["changed"]==r["max_error"]=="0"
        assert int(r["size"])==197+18476+int(r["points"])*29
        check(scores,s,arms,refs[s])
        for k in ("valid","views","r3_n","r7_n"):
            assert scores[s,"ahead"][k]==clock[s,"ahead_0"][k]
    for k in ("ok10_pct","ok2_pct","psnr","ssim","lpips"):
        new=mean(float(scores[s,"ahead"][k])for s in TUM)
        prior=mean(float(clock[s,"ahead_"+str(j)][k])for s in TUM for j in range(8))
        print(k,new,"delta vs batch mean",new-prior)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
