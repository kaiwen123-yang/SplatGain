"""Eight order-balanced batches with the colour update and its actual output file inside the clock."""
import fcntl
import json
import os
import sys
from unittest.mock import patch

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments import v8_budget as raw
from experiments import v8_deployment as prior
from experiments.v8_native import NATIVE,verify as binaries

OUT=ROOT/"color_clock"
LIB=ROOT/"view_native"/"direction.so"
REPS=tuple(range(8))
LEVELS={"flat":0,"luma":1,"vector":3}
ORDER=("go","vector","odds","flat","luma")
MODES={"odds":prior.MODES["odds"],**{k:(160,16,8,"directional")for k in LEVELS}}
PERM=(ORDER,("odds","luma","vector","go","flat"),("flat","go","vector","luma","odds"),
      ("luma","flat","odds","vector","go"))


def rotation(j):
    start=j%4
    seq=PERM[start] if j<4 else PERM[start][::-1]
    return raw.TUM[start:]+raw.TUM[:start],seq


def request(j,name,scenes):
    from experiments.v3ad_sensor import source_folder
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_color_clock","external",str(j)]
    if name=="odds":
        return prior.command(name,scenes,raw.directory(j,name))
    folder=ROOT/"residual_fit/odds/11"
    saved=json.loads((folder/"verified.json").read_text())
    assert saved["kind"]=="odds" and saved["step"]==480
    return [sys.executable,"-B","-m","splatgain.v8_color_process","--input",*(source_folder(s,4)for s in scenes),
           "--destination",raw.directory(j,name),"--native",NATIVE,"--weights",folder/"model.pt",
           "--sha256",saved["net"],"--direction",LIB,"--module-sha256",sha(LIB),
           "--channels",str(LEVELS[name]),"--batch","2"]


def verify(j,name,order,info,energy):
    if name not in LEVELS:
        rows=prior.verify(j,name,order,info,energy)
        for a in rows:
            a.update(new_s=0.,extra_s=0.,pre_bytes=a["size"],active=0)
        return rows
    import numpy as np
    from experiments import v8_store
    from splatgain.v8_radiance import unpack
    repo=binaries()
    path=raw.directory(j,name)
    rec=json.loads((path/"session.json").read_text())
    assert rec["channels"]==LEVELS[name] and rec["direction_batch"]==2
    assert rec["direction"]==sha(LIB) and rec["model"]==sha(ROOT/"residual_fit/odds/11/model.pt")
    assert rec["kind"]=="odds"and rec["clearance"]==repo["guard.so"] and rec["adjoint"]==repo["adjoint.so"]
    assert rec["ratio"]==.65 and rec["threads"]==16 and rec["support_threads"]==4 and rec["chunk"]==32
    with patch.object(v8_store,"parts",lambda buf:unpack(buf)[0]):
        rows=raw.verify(j,name,order,info,energy,checkpoint="residual_fit/odds/11/model.pt",
                  tracker=repo["track"],seed=repo["seed.so"])
    for i,(row,item)in enumerate(zip(rows,rec["records"],strict=True)):
        d=path/f"{i:04d}"
        assert not (d/"tracker/mav0/fine.bin").exists()
        base,coeff=unpack((d/"field.bin").read_bytes())
        n=0
        for x,y in zip(base,coeff,strict=True):
            assert y.shape==(len(x),3,LEVELS[name])
            if LEVELS[name]:
                n+=int((y!=0).any(axis=(1,2)).sum())
                contrast=np.minimum(x[:,11:],1.-x[:,11:])
                assert np.all(np.linalg.norm(y.astype("f"),axis=1)/512.<=contrast+1.e-6)
        row.update(new_s=item["direction_s"],extra_s=item["finish_s"],pre_bytes=item["first_size"],active=n)
        assert 0.<row["new_s"]<=row["extra_s"]<=row["mapping_s"]
    return rows


def score(s):
    import torch
    from experiments import v8_panel
    from experiments.v3h_render import scene
    from experiments.v8_store import init,gpu,parts
    from experiments.v8_radiance import layers,draw
    init()
    with torch.inference_mode():
        entries=[v for v in v8_panel.maps(s,False)if v[0]in("compact","separate")]
        for item in read(ROOT/"results/color_clock.csv"):
            if item["scene"]!=s:
                continue
            a,j=item["arm"],item["rep"]
            f=raw.path(int(j),a,int(item["position"]),s)
            assert sha(f)==item["map_id"]
            mode="mix_rgb"
            if a=="go":
                cloud=scene(f)
            elif a in LEVELS:
                cloud=layers(f.read_bytes())
                mode="directional"
            else:
                cloud=tuple(gpu(q) for q in parts(f.read_bytes()))
            entries.append((a+"_"+j,cloud,mode))
        original=v8_panel.dot
        def decode(g,ctx,mode):
            if mode!="directional":
                return original(g,ctx,mode)
            K,V,c,_,_,_,_,absent=ctx
            z,rgb=draw(g,V,K[0],*c.shape[1:3],absent)
            return z,(255.*rgb).clamp(0.,255.).byte()
        with patch.object(v8_panel,"dot",decode):
            records=v8_panel.score(s,entries)
        assert len(records)==len(ORDER)*len(REPS)+2
        v8_panel.validate(s,records)
        save("color_clock_score_"+s,records)


def queue():
    binaries()
    for a in ("validation","direction_check","radiance"):
        assert (ROOT/f"receipts/{a}.exit").read_text().strip()=="0"
    assert sha(LIB)==json.loads((LIB.parent/"code.json").read_text())["binary"]
    for j in REPS:
        seq=rotation(j)[1]
        assert sorted(seq)==sorted(ORDER) and abs(seq.index("go")-seq.index("vector"))==1
        assert rotation((j+4)%8)[1]==seq[::-1]
    jobs={"time":(set(),"v8_color_clock",["measure"],["results/color_clock.csv"])}
    for s in raw.TUM:
        jobs[s]=({"time"},"v8_color_clock",["score",s],[f"results/color_clock_score_{s}.csv"])
    run("color_clock",jobs,4)
    save("color_clock_score",[r for s in raw.TUM for r in read(ROOT/f"results/color_clock_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,ORDER=ORDER,MODES=MODES,REPS=REPS,RESULT="color_clock",
                        request=request,profile=prior.monitor):
        if not sys.argv[1:]:
            queue()
        elif sys.argv[1]=="measure":
            base=raw.verify
            # Pass the original verifier explicitly to avoid recursion when raw.measure dispatches.
            def dispatch(j,name,order,info,energy):
                with patch.object(raw,"verify",base):
                    return verify(j,name,order,info,energy)
            with (ROOT/"log"/"meter.lock").open("a")as lock,patch.object(raw,"verify",dispatch):
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure(rotation=rotation)
        elif sys.argv[1]=="external":
            j=int(sys.argv[2])
            raw.cold.OUT=OUT
            if j>=4:
                raw.cold.TUM=rotation(j)[0]
            raw.cold.worker("go",j)
        elif sys.argv[1]=="score":
            score(sys.argv[2])
        else:
            raise ValueError("unknown phase")
