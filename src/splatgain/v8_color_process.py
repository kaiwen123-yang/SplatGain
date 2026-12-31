"""One literal cold process including the second colour fit, final file encoding and checksum."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter
from .v7_stream import digest
from .v8_pipeline import schedule
from .v8_deploy import infer,load,observations,K


def process(inputs,dest,native,weights,checksum,direction,identity,channels,batch,
            *,background=False,support=None,support_sha=None,strength=0.,prefetch=False,compact=False,alignment=None):
    if (not inputs or len(set(inputs))!=len(inputs) or channels not in (0,1,3)
            or batch not in (1,2,4) or not direction.is_file()):
        raise ValueError("unexpected directional deployment")
    if (strength not in (0.,.25,1.) or ((strength or prefetch or compact) and not background)
            or bool(support)!=bool(strength) or bool(support_sha)!=bool(strength)):
        raise ValueError("supply the support module and its digest for a covariance change")
    os.umask(0o077)
    dest.mkdir(parents=True,exist_ok=False)
    tic=perf_counter()
    rows=[]
    with ThreadPoolExecutor(1)as tracker,ThreadPoolExecutor(1)as builder,ThreadPoolExecutor(1)as stage:
        if alignment is None:
            jobs=schedule(inputs,dest,native,16,tracker,builder)
        else:
            if not (compact or prefetch)or not background:
                raise ValueError("motion compensation needs the compact writer and angular table")
            from .v9_pipeline import schedule as aligned_schedule
            jobs=aligned_schedule(inputs,dest,native,16,tracker,builder,*alignment)
        import torch
        from .v8_direction import native as functions,finish
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if digest(direction)!=identity:
            raise ValueError("incorrect direction module")
        op=functions(direction)
        if background:
            from .v8_context import means,reshape,SIZE
            if strength and digest(support)!=support_sha:
                raise ValueError("incorrect support module")
        if prefetch or compact:
            from .v8_prefetch import prepare,sparse
        if prefetch:
            torch.cuda.init()
            ready=stage.submit(prepare,jobs[0],dest/"0000",native)
        model=load("odds",weights,checksum)
        torch.cuda.synchronize()
        initial=perf_counter()-tic
        for i,job in enumerate(jobs):
            src,metadata=job.result()
            folder=dest/f"{i:04d}"
            assert src==folder/"tracker/mav0"
            planned=None
            if prefetch:
                planned=ready.result()
                planned.packet={name:value.cuda()for name,value in planned.packet.items()}
                if i+1<len(jobs):
                    ready=stage.submit(prepare,jobs[i+1],dest/f"{i+1:04d}",native)
            elif alignment is not None:
                planned=prepare(job,folder,native)
                planned.packet={name:value.cuda()for name,value in planned.packet.items()}
            start=planned.times[0]if planned is not None else perf_counter()
            written=infer(folder,native,model,32,4,2,preparation=planned)
            if planned is not None:
                planned.packet.clear()
                written["precompute_s"]=planned.mean_s
            assert metadata["scheduled"]==metadata["writes"]==written["frames"]
            # The full first map and its hash are produced within this new, empty destination.
            # No path outside this process is an editable input.
            field=folder/"field.bin"
            assert not field.is_symlink() and digest(field)==written["field"]
            torch.cuda.empty_cache()
            begin=perf_counter()
            original=field.read_bytes()
            stream=planned.stream if planned is not None else observations(src)
            if background:
                original=(sparse if prefetch or compact else reshape)(original,stream,K,support,strength)
                angular=planned.ambient if planned is not None else means(stream,K)
            tick=perf_counter()
            data=finish(original,stream,K,op,channels,batch)
            elapsed=perf_counter()-tick if background else perf_counter()-begin
            if background:
                data=angular+data
                written["context_s"]=tick-begin
            tmp=folder/"finalizing.bin"
            with tmp.open("xb")as out:
                out.write(data)
            tmp.replace(field)
            written["before_colour"]=written["field"]
            written["field"]=digest(field)
            written["first_size"]=written["size"]
            written["size"]=len(data)
            written["direction_s"]=elapsed
            written["finish_s"]=perf_counter()-begin
            torch.cuda.empty_cache()
            expected=written["first_size"]+49+3*channels*(written["total_old"]+written["total_new"])
            assert written["size"]==expected+(SIZE if background else 0)
            r=dict(index=i,**metadata,**written,mapping_s=perf_counter()-start,ready_s=perf_counter()-tic)
            (folder/"result.json").write_text(json.dumps(r,allow_nan=False))
            rows.append(r)
    record=dict(records=rows,model=checksum,load_s=initial,kind="odds",mode="directional",
           width=160,limit=16,cap=8,ratio=.65,threads=16,chunk=32,support_threads=4,color_batch=2,
           tracker=digest(native/"track"),seed=digest(native/"seed.so"),clearance=digest(native/"guard.so"),
           adjoint=digest(native/"adjoint.so"),direction=identity,channels=channels,direction_batch=batch,
           allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    if background:
        record.update(background_bytes=SIZE,strength=strength,support_module=support_sha)
    if prefetch or compact:
        record.update(prefetch=int(prefetch),sparse=True)
    if alignment is not None:
        record.update(motion_mode=alignment[0],motion_module=alignment[2],motion_threads=alignment[3])
    (dest/"session.json").write_text(json.dumps(record,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,nargs="+",required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--direction",type=Path,required=True)
    p.add_argument("--module-sha256",required=True)
    p.add_argument("--channels",type=int,choices=(0,1,3),required=True)
    p.add_argument("--batch",type=int,choices=(1,2,4),default=2)
    p.add_argument("--background",action="store_true")
    p.add_argument("--prefetch",action="store_true",help="one look-ahead recording and sparse rotation encoding")
    p.add_argument("--compact",action="store_true",help="sparse shape encoding, serial preparation")
    p.add_argument("--support",type=Path)
    p.add_argument("--support-sha256")
    p.add_argument("--strength",type=float,choices=(0.,.25,1.),default=0.)
    p.add_argument("--motion",choices=("profile","quick","image","balanced"))
    p.add_argument("--motion-module",type=Path)
    p.add_argument("--motion-sha256")
    p.add_argument("--motion-threads",type=int,default=5)
    a=p.parse_args()
    if bool(a.motion)!=bool(a.motion_module)or bool(a.motion)!=bool(a.motion_sha256):
        p.error("supply motion, module and checksum together")
    alignment=(a.motion,a.motion_module,a.motion_sha256,a.motion_threads)if a.motion else None
    process(a.input,a.destination,a.native,a.weights,a.sha256,a.direction,a.module_sha256,a.channels,a.batch,
            background=a.background,support=a.support,support_sha=a.support_sha256,strength=a.strength,prefetch=a.prefetch,compact=a.compact,alignment=alignment)
