"""Insert the writing-only correction before the first point of a map is built."""
import ctypes
import os
from time import perf_counter
from .v7_stream import checked_stream,digest
from .v8_pipeline import tracked


def adjusted_seed(future,module,policy,threads):
    dst,native,n,track_s=future.result()
    start=perf_counter()
    from .v9_native_motion import register
    src=dst/"tracker/mav0"
    sensor=checked_stream(src/"coarse.bin",n)
    root=dst/"revised/mav0"
    additional=register(src,root,module,policy,threads)
    field=dst/"seed.sg16"
    fn=ctypes.CDLL(str(native/"seed.so")).produce_seed
    fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    fn.restype=ctypes.c_int
    if fn(os.fsencode(root),os.fsencode(field),131.25,131.25,79.625,59.625):
        raise RuntimeError("initialization on revised stream failed")
    return src,dict(sensor=sensor,camera=digest(src/"gt_trajectory.csv"),writes=n,scheduled=n,
                    track_s=track_s,initial_s=perf_counter()-start,initial=digest(field),
                    registration=digest(dst/"tracker/registration.csv"),**additional)


def schedule(folders,destination,root,workers,tracker,builder,policy,module,checksum,threads):
    if not 1<=threads<=5 or digest(module)!=checksum:
        raise ValueError("unregistered CPU dispatch")
    sources=[tracker.submit(tracked,f,destination/f"{i:04d}",root,workers)for i,f in enumerate(folders)]
    from .v9_native_motion import native,PROFILES
    if policy not in PROFILES:
        raise ValueError("unknown motion profile")
    ops=native(module)
    return [builder.submit(adjusted_seed,task,ops,policy,threads)for task in sources]
