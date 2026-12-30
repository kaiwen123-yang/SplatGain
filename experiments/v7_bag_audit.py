"""Compare the private recorded RGB-D stream to original writer packets and reference views.
Only a fold aggregate can be published. The private index is streamed through SSH, never saved.
"""
import argparse
from pathlib import Path
import os
import struct
import json
import csv
import hashlib
import subprocess
import sys
from zipfile import ZipFile
import numpy as np


def sha(b):
    return hashlib.sha256(b).hexdigest()


def private_index():
    from lz4.frame import decompress
    from experiments.v4_sources import read
    from experiments.v3j_protocol import queries,lap
    root=Path(os.environ["COR"])
    ns=np.load(Path(os.environ["LAST"])/"corridor/indoor_retry_1219/eval_ns.npy")
    truth=root/"indoor_check_1219/reference"
    K=np.load(root/"paths/1/K.npy")
    index={}
    for fold in (1,2,3):
        base=root/"paths"/str(fold)
        assert np.array_equal(np.load(base/"K.npy"),K)
        for r in read(base/"list.csv"):
            i=int(r["id"])
            assert int(ns[i])==int(r["t"]) and i%8!=4
            item=[lap(i),"source",int(ns[i]),int(r["d"]),r["sha"]]
            assert index.setdefault(i,item)==item
        for i in queries(fold):
            rgb=decompress((truth/str(i)).read_bytes())
            z=decompress((truth/f"{i}.depth").read_bytes())
            assert len(z)==614400 and len(rgb)==921600 and i not in index
            index[i]=[fold,"query",int(ns[i]),0,sha(rgb+z)]
    assert sum(x[1]=="query"for x in index.values())==1158 and len(index)==4632
    return dict(K=K.ravel().tolist(),index=list(index.values()))


def stamp(b):
    s,n=struct.unpack_from("<II",b,4)
    return s*10**9+n


def camera(b):
    assert b[16:43].rstrip(bytes(1))==b"camera_color_optical_frame"
    assert struct.unpack_from("<II",b,44)==(480,640)
    name=struct.unpack_from("<I",b,52)[0]
    i=4+((52+name+3)//4)*4
    n=struct.unpack_from("<I",b,i)[0]
    offset=4+((i+7)//8)*8
    D=struct.unpack_from("<"+str(n)+"d",b,offset)
    K=struct.unpack_from("<9d",b,offset+n*8)
    return K,D


def audit(bag,reference):
    import cv2
    from mcap.reader import NonSeekingReader
    cv2.setNumThreads(1)
    K=np.array(reference["K"]).reshape(3,3)
    want={r[2]:r for r in reference["index"]}
    assert len(want)==4632
    cameras={"color":set(),"depth":set()}
    times={"color":[],"depth":[]}
    colors={}
    buffer, recent={},{}
    lut=None
    with ZipFile(bag)as archive:
        for name in sorted(k for k in archive.namelist()if k.endswith(".mcap")):
            with archive.open(name)as fp:
                for _,channel,msg in NonSeekingReader(fp,validate_crcs=True).iter_messages(log_time_order=False):
                    parts=channel.topic.split("/")
                    if len(parts)!=4 or parts[1]!="camera"or parts[2]not in times:
                        continue
                    key=parts[2]
                    if parts[3]=="camera_info":
                        cal=camera(msg.data)
                        assert np.array_equal(K.ravel(),cal[0])
                        cameras[key].add(cal)
                        if key=="color"and lut is None:
                            lut=cv2.initUndistortRectifyMap(K,np.array(cal[1]),None,K,(640,480),cv2.CV_16SC2)
                    if parts[3]!="image_raw":
                        continue
                    b=msg.data
                    t=stamp(b)
                    times[key].append(t)
                    assert b[16:43].rstrip(bytes(1))==b"camera_color_optical_frame"and struct.unpack_from("<II",b,44)==(480,640)
                    if key=="depth":
                        assert len(b)==614472
                        z=np.frombuffer(b,dtype="<u2",offset=72).copy()
                        z[(z<300)|(z>8000)]=0
                        # Finish combined digests for only the nearby colour frames.
                        for ts in list(recent):
                            if abs(t-ts)<=12000000:
                                recent[ts][1][t]=sha(recent[ts][0]+z.tobytes())
                            if t-ts>250000000:
                                del recent[ts]
                        buffer[t]=z.tobytes()
                        while len(buffer)>24:
                            del buffer[next(iter(buffer))]
                    elif t in want:
                        if lut is None:
                            raise ValueError("camera metadata must precede evaluation")
                        assert len(b)==921672
                        im=cv2.remap(np.frombuffer(b,np.uint8,offset=72).reshape(480,640,3),*lut,cv2.INTER_LINEAR)
                        data=im.tobytes()
                        colors[t]={d:sha(data+v)for d,v in buffer.items()if abs(t-d)<=12000000}
                        recent[t]=(data,colors[t])
            print("checked segment",len(times["color"]),len(times["depth"]),flush=True)
    assert all(len(a)==1 for a in cameras.values())and not any(next(iter(cameras["depth"]))[1])
    a,b=[np.sort(np.asarray(times[x],dtype=np.int64)) for x in ("color","depth")]
    def near(t,values):
        j=np.searchsorted(values,t)
        return min(values[max(0,j-1):j+1],key=lambda u:abs(int(u)-t))
    rows=[]
    for fold in (1,2,3):
        for role in ("source","query"):
            diffs=[]
            exact=mutual=known=0
            for t,(f,r,_,ts,h)in want.items():
                if (f,r)!=(fold,role):
                    continue
                u=int(near(t,b))
                mutual+=int(near(u,a)==t and abs(u-t)<=12000000)
                exact+=int(h==colors[t].get(u))
                known+=int(ts==u or (role=="query"and ts==0))
                diffs.append(abs(u-t)*1.e-6)
            rows.append(dict(fold=fold,role=role,frames=len(diffs),paired=mutual,source_time_or_na=known,
                             exact_rgbd=exact,median_ms=round(float(np.median(diffs)),6),max_ms=round(max(diffs),6),
                             camera_info_unique_color=len(cameras["color"]),camera_info_unique_depth=len(cameras["depth"])))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bag",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--ssh")
    p.add_argument("--remote-repo")
    opt=p.parse_args()
    if opt.bag:
        command='export CODEX_HOOK=0; cd '+__import__('shlex').quote(opt.remote_repo)+' && export SG_V3=$(cd ../../SplatGain-v3af && pwd) && source experiments/v4_env.sh && python -B -m experiments.v7_bag_audit'
        reference=json.loads(subprocess.check_output(["ssh",opt.ssh,command]))
        result=audit(opt.bag,reference)
        print(result)
        with opt.output.open("x",newline="",encoding="ascii")as stream:
            w=csv.DictWriter(stream,fieldnames=result[0],lineterminator="\n")
            w.writeheader()
            w.writerows(result)
    else:
        if sys.stdout.isatty():
            raise RuntimeError("private index must be piped to the local verifier")
        print(json.dumps(private_index()))
