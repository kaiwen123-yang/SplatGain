"""From a registered TUM recording to G/H/I fields, with no cached sensor, graph or trial artifacts."""
import argparse
import os
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .v7_stream import prep,digest


def mapping_grid(color,depth,k,width):
    if width not in (160,320,640)or color.shape!=(*depth.shape,3)or depth.shape[1:]!=(480,640):
        raise ValueError("expected calibrated native frames and a supported output width")
    if width==640:
        return color,depth,k
    step=640//width
    return color[:,1::step,1::step],depth[:,1::step,1::step],[k[0]/step,k[1]/step,(k[2]-1)/step,(k[3]-1)/step]


def restore(family,kind,weights,checksum):
    """Load only a trusted local training release, after byte identity verification."""
    if len(checksum)!=64 or digest(weights)!=checksum:
        raise ValueError("inference weight mismatch")
    if kind not in ("joint","pooled","outer","both"):
        raise ValueError("unknown control")
    import torch
    from .v7_ownership import Ownership
    from .v7_competition import Competition
    from .v7_restoration import Restoration
    net={"G":Ownership,"H":Competition,"I":Restoration}[family](kind)
    raw=torch.load(weights,map_location="cpu",weights_only=True,mmap=True)
    ref=net.state_dict()
    if set(raw)!=set(ref) or any(not isinstance(t,torch.Tensor)or t.dtype!=ref[k].dtype or
            t.shape!=ref[k].shape or not torch.isfinite(t).all()for k,t in raw.items()):
        raise ValueError("wrong parameter inventory")
    net.load_state_dict(raw,strict=True)
    return net.eval().cuda()


def clock():
    import torch
    torch.cuda.synchronize()
    return time.monotonic()


class Mapper:
    def __init__(self,network,family,*,width=640,windows=8,anchor=None,engine="graph",direction=True):
        if family not in ("G","H","I")or width not in (160,320,640)or not 1<=windows<=40:
            raise ValueError("unrecognized mapping configuration")
        if engine not in ("graph","static","eager"):
            raise ValueError("unknown execution mode")
        self.net=network
        self.family=family
        self.width=width
        self.windows=windows
        self.anchor=anchor
        self.engine=engine
        self.direction=direction
        self.runners={}

    def __call__(self,c,z,k,T,g,e):
        import torch
        with torch.inference_mode():
            return self.map(c,z,k,T,g,e)

    def map(self,c,z,k,T,g,e):
        import torch
        import numpy as np
        from .v7_service import map_inputs,decode,encode
        from .v7_route import regions,expand
        from .v7_radiometry import build
        from .v7_windows import split
        from .v7_remedy import reliability,infer,deliver
        from .v7_replay_net import Replay
        if len(c)!=len(T)or not 7<=len(T)<=256 or not np.isfinite(T).all():
            raise ValueError("requires 7 to 256 admitted, registered RGB-D cameras")
        start=clock()
        if self.anchor is None:
            base=torch.tensor(g,device="cuda")
        else:
            raw=map_inputs(self.anchor,c,z,k,T,g,e,"protected")
            base=torch.tensor(decode(raw),device="cuda")
        established=clock()
        c,z,k=mapping_grid(c,z,k,self.width)
        cap={160:96,320:370,640:1200}[self.width]
        f,b,segments,counts=regions(c,z,k,T,base,e,tiles=self.windows,cap=cap)
        depth=torch.tensor(z.astype("f")/5000.,device="cuda").contiguous()
        rgb=torch.tensor(c,device="cuda").contiguous()
        formed=clock()
        if self.family!="G":
            data={name:b[name].transpose(0,1).flatten(1,2).contiguous()for name in ("px","id","match","proposal","depth")}
            data.update(depth=data["depth"].float(),proposal=data["proposal"].float())
            extra=split(build(rgb,depth,k,T,f,data))
            b.update({key:value.half()if value.dtype==torch.float32 else value for key,value in extra.items()})
            del extra,data
        assert all(t.isfinite().all()for t in b.values())
        groups=(np.arange(len(T))>=len(T)//2).astype("i")
        agreement=reliability(base,f,counts,k,T,depth,rgb,groups)
        observed=clock()
        size=min(18,len(T))
        if self.engine!="eager"and size not in self.runners:
            self.runners[size]=Replay(self.net,b,capture=self.engine=="graph")
        loaded=clock()
        if self.engine=="eager":
            record=infer(self.net,b)
        else:
            record=self.runners[size](b)
        assert all(t.isfinite().all()for t in record.values())
        inferred=clock()
        del b
        ev=expand(segments,depth)
        out,count=deliver(base,f,ev,rgb,depth,k,T,record,directional=self.direction,
                          agreement=agreement,mode="landmark")
        written=clock()
        raw=encode(out.cpu().numpy())
        assert len(decode(raw))==len(out)
        ready=clock()
        return raw,dict(start_s=established-start,form_s=formed-established,observe_s=observed-formed,
                  capture_s=loaded-observed,network_s=inferred-loaded,write_s=written-inferred,
                  encode_s=ready-written,total_s=ready-start,points=len(out),seed_points=len(g),source=len(base),
                  candidates=len(f),proposed=int(count[0]),possible=int(count[1]),shrunk=int(count[2]),
                  windows=self.windows,ray_count=256*self.windows*len(T),mapping_width=self.width,
                  peak_allocated=torch.cuda.max_memory_allocated())


def execute(args):
    if not 1<=args.threads<=64:
        raise ValueError("thread count out of range")
    if (args.anchor is None)!=(args.anchor_sha256 is None):
        raise ValueError("specify both the anchor and its hash")
    build=args.build_root.resolve()
    os.environ["SG_RUN"]=str(build)
    native=build/"stream_native"
    if not all((native/p).is_file()for p in ("track","seed.so")):
        raise FileNotFoundError("run the stream build first")
    (build/"tmp").mkdir(exist_ok=True)
    dest=args.output.resolve()
    dest.mkdir(exist_ok=False,parents=True)
    def folder(i):
        return dest/f"{i:04d}"
    clocks=[]
    start=time.monotonic()
    with ThreadPoolExecutor(1)as workers:
        def prepare(j):
            return workers.submit(prep,args.input[j].resolve(),folder(j),native,args.threads)
        job=prepare(0)
        from .v7_service import initialize,unpack_stream,load_weights,unpack
        initialize()
        net=restore(args.family,args.kind,args.weights,args.sha256)
        anchor=None if args.anchor is None else load_weights(args.anchor,args.anchor_sha256)
        mapper=Mapper(net,args.family,width=args.width,windows=args.windows,anchor=anchor,
                       engine=args.engine,direction=not args.scalar)
        load=clock()-start
        for j in range(len(args.input)):
            if j and not args.pipeline:
                job=prepare(j)
            src,info=job.result()
            if args.pipeline and j+1<len(args.input):
                job=prepare(j+1)
            if info["scheduled"]!=info["writes"]:
                raise RuntimeError("incomplete camera schedule")
            t0=time.monotonic()
            c,z,k,T,e=unpack_stream(src)
            g=unpack((folder(j)/"seed.sg16").read_bytes())
            payload,stats=mapper(c,z,k,T,g,e)
            p=folder(j)/"field.sgx"
            p.with_suffix(".part").write_bytes(payload)
            p.with_suffix(".part").replace(p)
            row=dict(index=j,model=args.sha256,field=digest(p),bytes=len(payload),**info,**stats)
            row.update(map_s=time.monotonic()-t0,ready_s=time.monotonic()-start)
            (folder(j)/"result.json").write_text(json.dumps(row,sort_keys=True)+"\n")
            clocks.append(row)
            print(json.dumps(row,sort_keys=True),flush=True)
            del c,z,g,T,e,payload
    result=dict(family=args.family,kind=args.kind,engine=args.engine,model=args.sha256,
             mode="overlap"if args.pipeline else "serial",anchor=args.anchor_sha256 or "none",
             width=args.width,directional=not args.scalar,tracker=digest(native/"track"),
             mapper=digest(native/"seed.so"),load_s=load,process_s=time.monotonic()-start,records=clocks)
    f=dest/"session.json"
    f.with_suffix(".part").write_text(json.dumps(result,sort_keys=True)+"\n")
    f.with_suffix(".part").replace(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",nargs="+",required=True,type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--build-root",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--anchor",type=Path)
    p.add_argument("--anchor-sha256")
    p.add_argument("--family",choices=("G","H","I"),required=True)
    p.add_argument("--kind",choices=("joint","pooled","outer","both"),default="joint")
    p.add_argument("--width",type=int,choices=(160,320,640),default=640)
    p.add_argument("--windows",type=int,default=8)
    p.add_argument("--engine",choices=("graph","static","eager"),default="graph")
    p.add_argument("--threads",type=int,default=20)
    p.add_argument("--pipeline",action="store_true")
    p.add_argument("--scalar",action="store_true",help="use the earlier isotropic optical update as a control")
    os.umask(0o077)
    execute(p.parse_args())


if __name__=="__main__":
    main()
