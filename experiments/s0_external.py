"""Independent short, given-pose GOFusion executions. Linux, prebuilt binary required."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from splatgain.real.sequence import Sequence, digest
from experiments.s1_video_audit import CLIPS


def file_hash(f):
    return sha256(f.read_bytes()).hexdigest()


def camera(frame, origin, factor):
    pose = frame.pose.copy()
    pose[:3,3] = origin + factor*(pose[:3,3]-origin)
    return pose


def prepare(seq, dst, factor):
    """Only read map frames. Both virtual grey slots reference the same RGB."""
    mav = dst/"mav0"
    for s in ("cam0","cam1","rgb0","depth0"):
        folder = mav/s/"data"
        folder.parent.mkdir(parents=True)
        if s.startswith("cam"):
            folder.symlink_to("../rgb0/data",target_is_directory=True)
        else:
            folder.mkdir()
    frames = seq.mapping()
    ids, poses, hashes = [],[],[]
    f0 = frames[0]
    for i,f in enumerate(frames):
        if f.size!=f0.size or not np.array_equal(f.K,f0.K):
            raise ValueError("variable intrinsics")
        # Constant offset keeps zero-based clocks away from the loader's sentinels.
        ns = 10**18 + round((f.time-f0.time)*1.e9)
        name = f"m{i:05}.png"
        color = np.rint(255*f.rgb).astype(np.uint8)
        z = np.where((f.depth>=.12)&(f.depth<=8.),f.depth,0.)
        depth = np.rint(1000*z).astype(np.uint16)
        T = camera(f,f0.pose[:3,3],factor)
        for stream,image in (("rgb0",color[...,::-1]),("depth0",depth)):
            if not cv2.imwrite(str(mav/stream/"data"/name),image):
                raise OSError("failed to encode map inputs")
        ids.append([ns,name])
        poses.append([ns,*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()])
        hashes.append(digest(color,depth,f.K,T))
    for s in ("cam0","cam1","rgb0","depth0","gt"):
        path = mav/("gt_trajectory.csv" if s=="gt" else s+"/data.csv")
        with path.open("x",newline="") as out:
            writer = csv.writer(out,lineterminator="\n")
            if s=="gt":
                writer.writerow(["timestamp","px","py","pz","qx","qy","qz","qw"])
                writer.writerows(poses)
            else:
                writer.writerow(["#timestamp [ns]","filename"])
                writer.writerows(ids)
    return f0, hashes


def configure(src, folder, first, mode, refine):
    folder.mkdir()
    h,w = first.size
    fx,fy,cx,cy = (first.K[i,j] for i,j in [(0,0),(1,1),(0,2),(1,2)])
    for name, edits in [
        ("okvis2.yaml",[("[640, 480]",f"[{w}, {h}]"),("[517.3, 516.5]",f"[{fx}, {fy}]"),
                        ("[318.6, 255.3]",f"[{cx}, {cy}]")]),
        ("se2.yaml",[("width: 640",f"width: {w}"),("height: 480",f"height: {h}"),
                     ("fx: 517.3",f"fx: {fx}"),("fy: 516.5",f"fy: {fy}"),
                     ("cx: 318.6",f"cx: {cx}"),("cy: 255.3",f"cy: {cy}"),
                     ("0.0002","0.001"),("near_plane: 0.4","near_plane: 0.12"),
                     ("far_plane: 10","far_plane: 8.0"),
                     ("gs_run_global_optimization: true","gs_run_global_optimization: "+str(refine).lower())])]:
        text = (src/name).read_text()
        for a,b in edits:
            if a not in text:
                raise ValueError("configuration template drift: "+a)
            text = text.replace(a,b)
        (folder/name).write_text(text)
    params = "optimization_params_tum_rgbd_gs.json"
    cfg = json.loads((src/params).read_text())
    cfg.update(geometry_supervision_enabled=mode=="dn",require_input_depth=mode=="dn")
    (folder/params).write_text(json.dumps(cfg,indent=2))
    return {f.name:file_hash(f) for f in sorted(folder.iterdir())}


def run(args):
    root = args.install.resolve()
    src = root/"src/GOFusion"
    app = root/"build/okvis2x_app_synchronous"
    rev = subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","-C",str(src),"status","--porcelain","--untracked-files=no"]):
        raise ValueError("tracked changes in external source")
    out = args.run.resolve()
    out.mkdir(parents=True,exist_ok=False)
    factor = 1. if args.scene=="bonn" else .256
    seq = Sequence(args.work/CLIPS[args.scene]/"sequence.json",args.stride)
    start = time.perf_counter()
    first, hashes = prepare(seq,out,factor)
    prep = time.perf_counter()-start
    report = dict(scene=args.scene, source=rev, executable=file_hash(app), shape=first.size,
                  manifest=seq.sha, factor=factor, inputs=hashes, prep_s=prep, trials={})
    for mode in args.modes:
        d = out/mode
        d.mkdir()
        cfg = d/"config"
        files = configure(src/"config/tum_rgbd",cfg,first,mode,args.refine)
        cmd = ["/usr/bin/time","-f","%e %U %S %M","-o",str(d/"resources"),
               str(app),"--gt-poses","--headless",str(cfg/"okvis2.yaml"),str(cfg/"se2.yaml"),
               str(out/"mav0"),str(d)]
        env = dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",OPENCV_LOG_LEVEL="ERROR",
                   GLOG_logtostderr="1")
        with (d/"run.log").open("xb") as log:
            subprocess.run(cmd,env=env,cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
        log = (d/"run.log").read_text(errors="replace")
        if any(key in log for key in ("Falling back to occupancy-only","Failed to initialize GS runtime")):
            raise RuntimeError("occupancy-only fallback")
        summary, = list(d.glob("*run_summary.csv"))
        with summary.open() as f:
            row, = list(csv.DictReader(f))
        ply, = list((d/"gs/merged").glob("iteration_*/point_cloud.ply"))
        times = dict(zip(("wall_s","user_s","system_s","peak_kib"),
                         map(float,(d/"resources").read_text().split()),strict=True))
        def poses(path):
            with path.open() as f:
                data = list(csv.reader(f))[1:]
            return [int(r[0]) for r in data],np.array([r[1:8] for r in data],float)
        ids, target = poses(out/"mav0"/"gt_trajectory.csv")
        ids2, measured = poses(d/"gt_trajectory.csv-gs.csv")
        if ids!=ids2 or len(ids)!=len(hashes):
            raise ValueError("GS pose timestamps differ from transmitted inputs")
        dt = np.max(np.abs(target[:,:3]-measured[:,:3]))
        dq = np.max(np.minimum(np.linalg.norm(target[:,3:]-measured[:,3:],axis=1),
                               np.linalg.norm(target[:,3:]+measured[:,3:],axis=1)))
        if max(dt,dq)>1e-4 or int(row["final_global_gaussian_count"])<=0:
            raise ValueError("wrong poses or empty Gaussian output")
        checks = dict(poses=len(ids),max_translation_component=float(dt),max_quaternion_l2=float(dq),
                      rendered=len(list((d/"gs/rendered_rgb").glob("*.png"))),
                      integration_gap=len(ids)-int(row["save_iteration_frames"]),
                      frontend_warnings=log.count("TRACKING FAILURE"))
        report["trials"][mode] = dict(config=files,external=row,process=times,ply=file_hash(ply),
                                      refine=args.refine,checks=checks)
        print(args.scene,mode,row,times,checks,flush=True)
    (out/"receipt.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--scene",choices=CLIPS,required=True)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--refine",action="store_true")
    p.add_argument("--modes",nargs="+",choices=["rgb","dn"],default=["rgb","dn"])
    run(p.parse_args())
