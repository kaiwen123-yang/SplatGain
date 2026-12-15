"""Small local CUDA development check. Only the small model is saved and restored."""
import argparse
import gc
import io
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_fit import data_for, training, CohortModel, choose, update
from experiments.s2_evidence import Tiled,room,digest
from experiments.s2_inputs import write
from splatgain.birth import apply,assignment


def summary(v):
    return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))


def fingerprint(model):
    return digest(*(v.detach().cpu().numpy() for v in model.state_dict().values()))


def tick(model,opt,rng,data,batch):
    start = perf_counter()
    ids = torch.randint(len(data[0]),(batch,),generator=rng)
    samples = [t[ids].to("cuda") for t in data]
    torch.cuda.synchronize()
    loaded = perf_counter()
    loss,grad = update(model,opt,samples)
    torch.cuda.synchronize()
    end = perf_counter()
    return dict(loss=float(loss),gradient=float(grad),load_ms=(loaded-start)*1000,step_ms=(end-loaded)*1000,
                total_ms=(end-start)*1000)


def checkpoint(model,opt,gen,data,batch):
    snapshot = io.BytesIO()
    torch.save(dict(state=model.state_dict(),optimizer=opt.state_dict(),sampler=gen.get_state(),
                    cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),snapshot)
    size = snapshot.tell()
    snapshot.seek(0)
    direct = tick(model,opt,gen,data,batch)
    expected = fingerprint(model)
    stored = torch.load(snapshot,weights_only=True,map_location="cpu")
    replica = CohortModel().cuda()
    replica.load_state_dict(stored["state"])
    optim = torch.optim.AdamW(replica.parameters(),lr=.002)
    optim.load_state_dict(stored["optimizer"])
    generator = torch.Generator().set_state(stored["sampler"])
    torch.set_rng_state(stored["cpu"])
    torch.cuda.set_rng_state(stored["gpu"])
    resumed = tick(replica,optim,generator,data,batch)
    if direct["loss"]!=resumed["loss"] or fingerprint(replica)!=expected:
        raise ValueError("resume did not reproduce the next optimizer step")
    return dict(bytes=size,next_loss=direct["loss"],weights=expected,bitwise=True)


@torch.no_grad()
def submit(model,folder,work):
    # Never use the independent office. Render a known map camera and compare an actual edit.
    room_name = "vista_b3"
    _,_,frames,epochs = room(work,room_name)
    backend = Tiled("cuda")
    result = []
    with np.load(folder/(room_name+".npz"),allow_pickle=False) as f:
        x,c = [torch.from_numpy(f[k]).cuda() for k in ("features","counts")]
        pred = model.eval()(x,c)
        decisions = choose(pred[...,0]-pred[...,1],c).cpu().numpy()
        for i,((field,reg),action) in enumerate(zip(epochs,decisions,strict=True)):
            if digest(reg)!=f["identities"][i]:
                raise ValueError("cohort mismatch")
            camera = frames[3*i+2]
            codes = assignment(reg,action)
            changed = apply(field,codes,camera.pose[:3,:3])
            before,_,_ = backend(field,camera.K,camera.pose,camera.size)
            after,_,stats = backend(changed,camera.K,camera.pose,camera.size)
            result.append(dict(uid=camera.uid,edited=int(np.count_nonzero(codes)),
                               z_changed=int(np.count_nonzero(before[...,5]!=after[...,5])),
                               max_channel_delta=float(np.abs(after-before).max()),
                               explicit_buffer_bytes=int(stats["device_bytes"])))
    return result


def probe(folder,work,data,width,batch,warm,measured):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_free,total = torch.cuda.mem_get_info()
    torch.manual_seed(11)
    model = CohortModel("coupled",6,width,4 if width==32 else 12).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.002 if width==32 else .0001)
    gen = torch.Generator().manual_seed(711)
    rows = [tick(model,opt,gen,data,batch) for _ in range(warm+measured)]
    measured_rows = rows[warm:]
    stats = {k:summary([r[k] for r in measured_rows]) for k in ("load_ms","step_ms","total_ms")}
    result = dict(blocks=6,width=width,batch=batch,heads=4 if width==32 else 12,
                  parameters=sum(p.numel() for p in model.parameters()),warm=warm,first=rows[0],
                  last=rows[-1],timing=stats,free_before=start_free,capacity=total,
                  training_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved(),
                  free_after=torch.cuda.mem_get_info()[0],effective_steps_s=1000/stats["total_ms"]["mean"])
    if width==32:
        result["checkpoint"] = checkpoint(model,opt,gen,data,batch)
        result["map_write"] = submit(model,folder,work)
    print(width,batch,result["training_peak"],result["effective_steps_s"],flush=True)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose new output")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    sources = ["bonn","vista","vista_new"]
    d = data_for(args.folder,sources)
    dataset = training(d,sources,True)
    report = dict(scope="FP32 48 regional tokens. Real cached features, no gradients through map. Width 768 only capacity smoke.",
                  torch=str(torch.__version__),device=torch.cuda.get_device_name(),rooms=sources,
                  load_once_ms=1000*(perf_counter()-start),prefixes=len(dataset[0]),configs=[])
    report["configs"].append(probe(args.folder,args.work,dataset,32,8,20,100))
    if torch.cuda.mem_get_info()[0]>4*1024**3:
        report["configs"].append(probe(args.folder,args.work,dataset,768,1,1,3))
    write(args.output,report)
