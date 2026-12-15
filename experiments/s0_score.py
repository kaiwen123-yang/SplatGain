"""Score frozen external PLYs. The reference RGB bridge runs in a separate pass."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s0_external import CLIPS, Sequence, camera, file_hash
from splatgain.decision import transitions
from splatgain.tiled import Tiled


def read_ply(path):
    with path.open("rb") as f:
        fields = []
        count = None
        if f.readline().strip()!=b"ply" or f.readline().strip()!=b"format binary_little_endian 1.0":
            raise ValueError("expected little-endian PLY")
        for line in f:
            words = line.decode("ascii").split()
            if words==["end_header"]:
                break
            if words[:2]==["element","vertex"]:
                count = int(words[2])
            elif words[:2]==["property","float"]:
                fields.append(words[2])
            elif words[:1]!=["comment"]:
                raise ValueError("unknown PLY header")
        layout = ["x","y","z","nx","ny","nz"]+[f"f_dc_{i}" for i in range(3)]
        layout += [f"f_rest_{i}" for i in range(45)]+["opacity"]
        layout += [f"scale_{i}" for i in range(3)]+[f"rot_{i}" for i in range(4)]
        if fields!=layout or not count:
            raise ValueError("unexpected attributes")
        raw = np.fromfile(f,dtype="<f4").reshape(count,len(fields))
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite PLY")
    return raw


def to_field(raw):
    # The external file stores the unactivated scale, alpha and wxyz quaternion.
    return dict(ids=np.arange(len(raw),dtype=np.int64),center=raw[:,:3],
        log_scale=raw[:,55:58],opacity_logit=raw[:,54],
        orientation=Rotation.from_quat(raw[:,[59,60,61,58]]).as_matrix(),
        rgb=np.full((len(raw),3),.5))


class RGB:
    """Optional local ABI wrapping the external renderer with full view-dependent SH."""
    def __init__(self,path):
        self.lib = ct.CDLL(str(path))
        self.lib.load_map.argtypes = [ct.c_long,ct.c_int,ct.c_void_p]+[ct.c_int]*5
        self.lib.project.argtypes = [ct.c_int,ct.c_int]+[ct.c_float]*4+[ct.c_void_p]*2
        self.lib.err_text.restype = ct.c_char_p

    def load(self,raw):
        if self.lib.load_map(len(raw),raw.shape[1],raw.ctypes.data,6,9,54,55,58):
            raise ValueError(self.lib.err_text())

    def render(self,frame,pose):
        out = np.empty((*frame.size,3),np.uint8)
        T = np.ascontiguousarray(np.linalg.inv(pose).T,np.float32)
        k = frame.K
        if self.lib.project(frame.size[1],frame.size[0],k[0,0],k[1,1],k[0,2],k[1,2],
                            T.ctypes.data,out.ctypes.data):
            raise ValueError(self.lib.err_text())
        return out


def evaluate(args):
    renderer = RGB(args.bridge) if args.bridge else Tiled("cpu")
    result = dict(kind="native_RGB8" if args.bridge else "shared_threshold_geometry",
                  bridge_sha=file_hash(args.bridge) if args.bridge else None, clips={})
    for name,folder in CLIPS.items():
        d = args.runs/name
        receipt = json.loads((d/"receipt.json").read_text())
        seq = Sequence(args.work/folder/"sequence.json",1)
        if seq.sha!=receipt["manifest"] or receipt["shape"]!=[480,640]:
            raise ValueError("wrong sequence or grid")
        origin = np.array(seq.maps[0]["T_wc"])[:3,3]
        queries = seq.scoring()
        scene = result["clips"][name] = dict(receipt=receipt,methods={})
        for mode,run in receipt["trials"].items():
            ply, = list((d/mode/"gs/merged").glob("iteration_*/point_cloud.ply"))
            if file_hash(ply)!=run["ply"]:
                raise ValueError("map changed")
            raw = read_ply(ply)
            if len(raw)!=int(run["external"]["final_global_gaussian_count"]):
                raise ValueError("different point count")
            views = []
            item = scene["methods"][mode] = dict(views=views,points=len(raw))
            if args.bridge:
                renderer.load(raw)
                parity = []
                for i in (0,len(seq.maps)//2,len(seq.maps)-1):
                    f = seq._read(seq.maps[i],False)
                    gt = cv2.imread(str(d/mode/f"gs/rendered_rgb/m{i:05}.png"))
                    predicted = renderer.render(f,camera(f,origin,receipt["factor"]))
                    parity.append(float(np.abs(gt[:,:,::-1].astype(float)-predicted).mean()))
                item["reload_mae_8bit"] = parity
                if max(parity)>1.:
                    raise ValueError(("RGB reload diverged",name,mode,parity))
                for q in queries:
                    im = renderer.render(q,camera(q,origin,receipt["factor"]))
                    views.append(dict(uid=q.uid,mse=float(np.mean((im/255.-q.rgb)**2))))
                item["psnr_db"] = float(-10*np.log10(np.mean([v["mse"] for v in views])))
                print(name,mode,item["psnr_db"],parity,flush=True)
            else:
                field = to_field(raw)
                for q in queries:
                    im,_,stats = renderer(field,q.K,camera(q,origin,receipt["factor"]),q.size)
                    z = np.where(im[...,5]>0,im[...,5],np.inf)
                    counts = {str(cm):transitions(z,z,q.depth,cm/100).sum(0).tolist() for cm in (10,5)}
                    views.append(dict(uid=q.uid,counts=counts,render_ms=stats["total_ms"]))
                item["counts"] = {cm:np.sum([v["counts"][cm] for v in views],0).tolist()
                                  for cm in ("10","5")}
                print(name,mode,item["counts"]["10"],flush=True)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--bridge",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    cv2.setNumThreads(1)
    r = evaluate(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(r,f,allow_nan=False,indent=2)
        f.write("\n")
