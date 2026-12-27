"""Intervene only on camera geometry or two sets of optical peaks in a frozen delivery."""
from hashlib import sha256
import numpy as np
from .v3x_compact import DTYPE,HEADER,MAGIC


# Bit order: camera displacement, old-peak retirement, new-peak screening.
SWAPS={(0,0,0):"union",(1,0,0):"pose",(0,1,0):"retire",(0,0,1):"admit",
       (0,1,1):"mask",(1,0,1):"keep",(1,1,0):"full_birth",(1,1,1):"joint"}


def fields(blob):
    if len(blob)<HEADER.size+32:
        raise ValueError("incomplete input")
    version,n,*bounds=HEADER.unpack_from(blob)
    if version!=MAGIC or n<2 or len(blob)!=HEADER.size+32+n*DTYPE.itemsize:
        raise ValueError("invalid field")
    if not np.isfinite(bounds).all() or np.any(np.array(bounds[:3])>bounds[3:]):
        raise ValueError("inconsistent spatial extent")
    if sha256(memoryview(blob)[:-32]).digest()!=blob[-32:]:
        raise ValueError("broken field seal")
    return np.frombuffer(blob,dtype=DTYPE,count=n,offset=HEADER.size)


def alpha(blob):
    return fields(blob)["alpha"]


def alter(blob,peak):
    old=alpha(blob)
    if peak.shape!=old.shape or peak.dtype!=np.uint8 or np.any((peak!=0)&(peak!=old)):
        raise ValueError("only original and suppressed peaks are allowed")
    if np.array_equal(peak,old):
        return blob
    payload=bytearray(memoryview(blob)[:-32])
    np.frombuffer(payload,dtype=DTYPE,count=len(peak),offset=HEADER.size)["alpha"]=peak
    return bytes(payload)+sha256(payload).digest()


def splice(original,adjusted,selected,boundary,code):
    if code not in SWAPS:
        raise ValueError("bad causal toggle")
    a,b=fields(original),fields(adjusted)
    if (len(a)!=len(b) or not 0<boundary<len(a) or selected.shape!=(len(a),)
            or selected.dtype!=np.uint8 or any(not np.array_equal(a[k],b[k]) for k in ("alpha","rgb","s"))):
        raise ValueError("source inventory changed")
    peaks=selected.copy()
    if not code[1]:
        peaks[:boundary]=a["alpha"][:boundary]
    if not code[2]:
        peaks[boundary:]=a["alpha"][boundary:]
    return alter(adjusted if code[0] else original,peaks)
