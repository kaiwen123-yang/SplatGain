"""Link exact replay, finite score margin bounds and the original geometric interventions."""
import argparse
from itertools import product
from math import isfinite,log
from experiments.v9_check import HERE,table,index,emit,pct
from experiments.v9_partition_maps_check import SEGMENTS,SEEDS,groups

STAGES=("mid","final")


def verify():
    records=index(table(HERE/"certificate.csv"),"scene seed",[SEGMENTS,SEEDS])
    response=index(table(HERE/"response.csv"),"scene seed stage",[SEGMENTS,SEEDS,STAGES])
    previous=index(table(HERE/"partition_write.csv"),"scene arm")
    data=index(table(HERE/"options_write.csv"),"scene")
    for (s,n),v in records.items():
        old=previous[s,"mute_"+n]
        assert all(v[k]==old[j]for k,j in (("physical","either"),("action","changed"),("slots","slots")))
        assert v["groups"]==data[s,]["groups"]and 0<=int(v["precision_ties"])<=int(v["groups"])
        assert 0<=int(v["camera_proved"])<=int(v["groups"])-int(v["camera_changes"])
        assert 0<=int(v["field_proved"])<=int(v["action_proved"])<=int(v["slots"])-int(v["action"])
        assert int(v["field_proved"])<=int(v["slots"])-int(v["physical"])
        assert isfinite(float(v["envelope"]))and float(v["envelope"])>=0.
    assert sum(int(q["physical"])for q in records.values())==491
    for (s,n,k),v in response.items():
        assert v["candidates"]==data[s,]["incoming"]
        assert 0<int(v["owners"])<=int(data[s,]["groups"])
        assert float(v["entropy"])<=int(v["owners"])*log(9)+.001
        assert 0<=int(v["concentration"])<=int(v["owners"])
        assert all(0<=int(v[t])<=int(v["candidates"])for t in ("span_small","var_small","no_message","confident"))
        assert 0<=float(v["variance"])<=float(v["variance_cap"])+1.e-6
        assert 0<=float(v["maximum"])<=.250001
    print("verified",len(records),"interventions",len(response),"camera analyses")
    return records,response


def summaries(records,response):
    split=[(k,v)for k,v,m in groups()if m=="write"]+[("all",SEGMENTS)]
    for (g,scenes),stage in product(split,STAGES):
        c=[records[s,n]for s,n in product(scenes,SEEDS)]
        r=[response[s,n,stage]for s,n in product(scenes,SEEDS)]
        def total(k):
            return sum(int(v[k])for v in (r if k in r[0]else c))
        fields=("groups","slots","action","physical","camera_changes","camera_proved","action_proved",
                "field_proved","precision_ties","owners","candidates","concentration","confident",
                "span_small","var_small","no_message")
        yield dict(group=g,stage=stage,conditions=len(scenes),**{k:total(k)for k in fields},
              **{k+"_pct":pct(total(k),total("slots"))for k in ("field_proved","action_proved","physical")},
              **{k+"_pct":pct(total(k),total("candidates"))for k in ("confident","span_small","var_small","no_message")},
              camera_proved_pct=pct(total("camera_proved"),total("groups")),
              average_envelope=sum(float(v["envelope"])for v in c)/total("slots"),
              mean_variance=sum(float(v["variance"])for v in r)/total("candidates"),
              mean_upper_bound=sum(float(v["variance_cap"])for v in r)/total("candidates"),
              max_response=max(float(v["maximum"])for v in r))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    emit("certificate_summary",summaries(*verify()),args.check)
