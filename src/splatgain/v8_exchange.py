"""Exchange physical source-camera geometry and learned optical updates, without re-encoding a field."""
from hashlib import sha256
import numpy as np
from .v5_wire import HEADER,TYPE,decode


def bank_parts(data):
    split=int.from_bytes(data[:4],"little")+4
    if split<76 or split>=len(data):
        raise ValueError("invalid pair container")
    return data[4:split],data[split:]


def exchange(pose,edit):
    """Keep all old parameters from edit. Use only position and orientation from the pose donor on B."""
    _,motion=bank_parts(pose)
    old,surface=bank_parts(edit)
    if len(motion)!=len(surface)or pose[:4]!=edit[:4]:
        raise ValueError("different source dimensions")
    geometry=decode(motion)
    appearance=decode(surface)
    result=bytearray(motion)
    items=np.frombuffer(result,dtype=TYPE,count=len(geometry),offset=HEADER.size)
    other=np.frombuffer(surface,dtype=TYPE,count=len(geometry),offset=HEADER.size)
    items["s"]=other["s"]
    items["rgba"]=other["rgba"]
    result[-32:]=sha256(result[:-32]).digest()
    mixed=decode(result)
    assert np.array_equal(mixed[:,:7],geometry[:,:7])
    assert np.array_equal(mixed[:,7:],appearance[:,7:])
    return edit[:4]+old+bytes(result)
