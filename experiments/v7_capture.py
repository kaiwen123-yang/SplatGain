"""Graph replay with alternating independent recordings. Training contention is recorded, not removed."""
import sys
import os
import json
import time
import torch
import pynvml as nv
from experiments.v7_interpret import load_object,update
from experiments.v7_inner import Collector,probes,assess,clouds
from experiments.v7_effects import model
from experiments.v7_map import ROOT,setup,run,emit,read,atomic,sha
from experiments.v7_scanbank import HERE,sealed
from experiments.v7_protocol import PLACE
from experiments.v5_summary import verify_group
from splatgain.v7_remedy import infer
from splatgain.v7_replay_net import Replay

VARIANTS=("dynamic","static","graph")
REPS=3


def layouts(packet):
    return {k:t.cuda()for k,t in packet.items()}


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.inference_mode()
def benchmark(family):
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    home=HERE/"capture"/family
    home.mkdir(exist_ok=True,parents=True)
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    def load():
        return len([p for p in nv.nvmlDeviceGetComputeRunningProcesses(card)if p.pid!=os.getpid()])
    network,_=model(family)
    net,digest=network.restore("joint",11)
    reference={}
    results=[]
    captures={}
    contexts={s:load_object(s)for s in PLACE}
    loaded={s:layouts(data[1])for s,data in contexts.items()}
    sample=loaded[PLACE[0]]
    d0=sync()
    replay=Replay(net,sample)
    d1=sync()
    static=Replay(net,sample,capture=False)
    print(family,"capture",d1-d0,"bytes",torch.cuda.max_memory_allocated())
    def predict(packet,variant):
        if variant=="dynamic":
            result=infer(net,packet)
        else:
            result=(replay if variant=="graph"else static)(packet)
            assert all(t.isfinite().all()for t in result.values())
        return result
    # Three equal-work warm-up calls. No image or pose in the captured output may be reused.
    for v in VARIANTS:
        predict(sample,v)
    for j in range(REPS):
        scenes=PLACE[j:]+PLACE[:j]
        for i,s in enumerate(scenes):
            p=loaded[s]
            start=(j+2*i)%len(VARIANTS)
            samples={}
            for k,a in enumerate(VARIANTS[start:]+VARIANTS[:start]):
                other=load()
                begin=sync()
                r=predict(p,a)
                duration=sync()-begin
                count=max(other,load())
                samples[a]=(r,duration,count,k)
            if j==0:
                reference[s]=samples["dynamic"][0]
            base=reference[s]
            for a in VARIANTS:
                r,duration,count,k=samples[a]
                assert set(r)==set(base)
                assert all(torch.equal(r[key],base[key])for key in ("old","px","match"))
                assert torch.equal(r["px"],p["px"].transpose(0,1).flatten(1,2))
                delta=(r["stats"].float()-base["stats"].float()).abs()
                pose=(r["pose"]-base["pose"]).abs()
                changed=int((r["stats"][...,:4].argmax(-1)!=base["stats"][...,:4].argmax(-1)).sum())
                worst=max(float((r[key].float()-base[key].float()).abs().mean())for key in r)
                results.append(dict(scene=s,method=a,round=j,order=k,family=family,model=digest,
                          estimate_s=duration,foreign=count,setup_s=d1-d0,mean=float(delta.mean()),
                          maximum=float(delta.max()),camera_mean=float(pose.mean()),camera_max=float(pose.max()),
                          changed=changed,worst_mean=worst,queries=p["px"].numel()))
                captures[j,s,a]=r
                print(family,s,a,j,duration,count,changed,worst)
    nv.nvmlShutdown()
    tag="graph_packet_"+family.lower()
    emit.save(tag,results)
    for s in PLACE:
        inputs=contexts[s]
        folder=home/s
        register=Collector(folder,s,sha(sealed(s,"field.pt")))
        register.put("protected",inputs[0][0])
        labels=["protected"]
        for j in range(REPS):
            for a in VARIANTS:
                restored,stats=update(inputs,captures[j,s,a],directional=True,mode="landmark")
                label=a+"_"+str(j)
                register.put(label,restored,digest,stats)
                labels.append(label)
        register.finish(labels)
    print("peak",torch.cuda.max_memory_allocated())


def evaluate(family,s):
    assert s in PLACE
    setup()
    torch.cuda.set_per_process_memory_fraction(.09)
    folder=HERE/"capture"/family/s
    records=json.loads((folder/"sealed.json").read_text())
    result=assess(s,list(probes(s)),clouds(folder,records))
    emit.save("graph_result_"+family.lower()+"_"+s,result)


if __name__=="__main__":
    os.umask(0o077)
    family=sys.argv[1]
    assert family in ("G","H","I")
    if len(sys.argv)==3:
        if sys.argv[2]=="capture":
            benchmark(family)
        else:
            evaluate(family,sys.argv[2])
    else:
        mod,_=model(family)
        mod.verify("joint",11)
        tag=family.lower()
        tasks={"predict":(set(),"v7_capture",[family,"capture"],[f"results/graph_packet_{tag}.csv",
                     *(f"object_study/capture/{family}/{s}/sealed.json"for s in PLACE)])}
        tasks.update({s:({"predict"},"v7_capture",[family,s],[f"results/graph_result_{tag}_{s}.csv"])for s in PLACE})
        run("graph_replay_"+tag,tasks,2)
        emit.save("graph_result_"+tag,[r for s in PLACE for r in read(ROOT/f"results/graph_result_{tag}_{s}.csv")])
        emit.save("graph_output_"+tag,[r for s in PLACE for r in
             json.loads((HERE/"capture"/family/s/"sealed.json").read_text())])
