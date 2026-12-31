"""Relate the finite response to concrete geometric action stability at fixed trained weights."""
import json
import os
import sys
import torch
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v9_partition_maps import CASES,HOME,checked,init,pack,decide,selected,load,SEEDS
from splatgain.v9_certificate import keep,mass,response


def estimates(result,packet):
    mask=packet["live"]
    var,span,off,cap=response(result.probability,result.camera,mask)
    peak=result.camera.max(1).values
    used=(packet["valid"][:,:,1]&mask)
    count=used.sum(1)
    entropy=-(result.camera*result.camera.clamp_min(1.e-12).log()).sum(1)
    return dict(owners=int((count>0).sum()),candidates=int(used.sum()),
                concentration=int(((peak>=.95)&(count>0)).sum()),confident=int((used&(peak[:,None]>=.95)).sum()),
                span_small=int(((span<.05)&used).sum()),var_small=int(((var<.001)&used).sum()),
                no_message=int((used&(off.abs().amax(-1)<.001)).sum()),
                variance=float(var[used].sum()),variance_cap=float(cap[used].sum()),
                entropy=float(entropy[count>0].double().sum()),maximum=float(off.abs().max()))


def test(buf,net,s,seed,verify=True):
    x=pack(buf)
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        a,y=net(x)
        b,z=net(x,variant="mute")
    assert torch.equal(a.logits,b.logits)
    identity=json.loads((HOME/s/"record.json").read_text())["entries"]
    options=[]
    for arm,result in (("conditional",y),("mute",z)):
        choice=decide(result,x)
        raw,_=selected(buf,choice)
        name=arm+"_"+str(seed)
        original=(HOME/s/(name+".bin"))
        if verify:
            assert raw==original.read_bytes() and sha(original)==identity[name]["field"]
        options.append(choice)
    (p,h,_,_),(q,r,_,_)=options
    action=p!=q
    pose=(p>1)&(q>1)&(h!=r)
    live=x["live"]
    ids=x["ids"]
    safe,stable,field,possible,eps=keep(y.logits,z.logits,live)
    changed=action[ids]&live
    physical=(action|pose)[ids]&live
    # If the actual float32 winner differs from the double recomputation, do not certify that group.
    matches=(y.camera.argmax(1)==mass(y.logits).argmax(1))&(z.camera.argmax(1)==mass(z.logits).argmax(1))
    safe=safe&matches
    stable=stable&matches[:,None]
    field=field&matches[:,None]
    assert not (stable&changed).any()and not (field&physical).any()
    assert (safe<=(y.camera.argmax(1)==z.camera.argmax(1))).all()
    data=dict(scene=s,seed=seed,groups=len(live),slots=int(live.sum()),action=int(changed.sum()),
              physical=int(physical.sum()),camera_changes=int((y.camera.argmax(1)!=z.camera.argmax(1)).sum()),
              camera_proved=int(safe.sum()),action_proved=int(stable.sum()),field_proved=int(field.sum()),
              envelope=float(eps.amax(-1)[live].sum()),precision_ties=int((~matches).sum()))
    breakdown=[dict(scene=s,seed=seed,stage=name,**estimates(result,x))for name,result in (("mid",a),("final",y))]
    return data,breakdown


@torch.inference_mode()
def inspect(seed):
    init()
    model=load("conditional",seed)
    records=[]
    stages=[]
    for s in CASES:
        details,stats=test(checked(s),model,s,seed)
        records.append(details)
        stages+=stats
        print(s,seed,details["physical"],details["field_proved"],flush=True)
    save(f"v9_certificate_{seed}",records)
    save(f"v9_response_{seed}",stages)


def queue():
    assert not json.loads((ROOT/"receipts/v9_partition_maps.json").read_text())["failed"]
    jobs={str(seed):(set(),"v9_certificate",[str(seed)],
        [f"results/v9_{k}_{seed}.csv"for k in ("certificate","response")])for seed in SEEDS}
    run("v9_certificate",jobs,3)
    for k in ("certificate","response"):
        save("v9_"+k,[v for seed in SEEDS for v in read(ROOT/f"results/v9_{k}_{seed}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,n=sys.argv
        assert int(n)in SEEDS
        inspect(int(n))
