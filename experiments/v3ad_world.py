"""Audit submap-to-world transfer and render the fitted external model at the supplied sensors."""
from pathlib import Path
import numpy as np
import cv2
import torch
import gsplat
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from experiments.eth_audit import entries
from experiments.v3h_render import numbers,scene
from experiments.v3ad_baseline import ALL,DEV,CONFIGS,HIGH,WORK,PUB,schedule,origin,digest,read,publish


def run(s,c):
    d = schedule(s,c) if c!="prior" else origin(s)
    if c!="prior":
        h, = read(d/"attempt.csv")
        if h["accepted"]!="1":
            return None
    r, = read(d/"verified.csv")
    root = d/"goRun/gs"
    merged, = (root/"merged").glob("*/point_cloud.ply")
    assert digest(merged)==r["sha"]
    all_points = numbers(merged)
    tt,cams = entries(d/"mav0/gt_trajectory.csv")
    tree = cKDTree(all_points[:,:3])
    cloud = scene(merged)
    assignments = []
    coordinates = []
    for sub in sorted(root.glob("submap_*")):
        matrix = np.loadtxt(sub/"T_WK.txt")
        raw, = sub.glob("*/point_cloud.ply")
        local = numbers(raw)
        proj = local[:,:3]@matrix[:3,:3].T+matrix[:3,3]
        _,ids = tree.query(proj[:min(128,len(proj))])
        offset = int(np.median(ids-np.arange(len(ids))))
        dst = all_points[offset:offset+len(local)]
        assert len(dst)==len(local) and offset>=0
        assignments.append((offset,len(local)))
        residual = np.linalg.norm(dst[:,:3]-proj,axis=1)
        lengths = np.linalg.norm(cams[:,:3]-matrix[:3,3],axis=1)
        rot = Rotation.from_matrix(matrix[:3,:3].T@Rotation.from_quat(cams[:,3:7]).as_matrix()).magnitude()
        k = int(np.argmin(lengths+rot))
        assert np.isfinite(residual).all()
        coordinates.append(dict(scene=s,variant=c,submap=sub.name,points=len(local),merged_start=offset,
                      nearest_index=k,anchor_distance_m=float(lengths[k]),anchor_angle_rad=float(rot[k]),
                      average_m=float(residual.mean()),maximum_m=float(residual.max()),over_10um=int((residual>1.e-5).sum())))
    cursor = 0
    for offset,n in sorted(assignments):
        assert offset==cursor
        cursor += n
    assert cursor==len(cloud[0])==len(all_points)
    import re
    text = (d/"config/se2.yaml").read_text()
    def val(key):
        v, = re.findall(r"(?m)^\s*"+key+r": ([0-9.]+)\s*$",text)
        return float(v)
    K = torch.tensor([[val("fx"),0.,val("cx")+.5],[0.,val("fy"),val("cy")+.5],[0.,0.,1.]],device="cuda")
    H,W = int(val("height")),int(val("width"))
    results = []
    clock = read(d/"mav0/depth0/data.csv")
    for i,(time,T,w) in enumerate(zip(tt,cams,clock,strict=True)):
        assert int(w["#timestamp [ns]"])==int(time)
        depth = cv2.imread(str(d/"mav0/depth0/data"/w["filename"]),-1)
        assert depth.shape==(H,W)
        target = depth.astype("d")/5000.
        valid = (target>=.30)&(target<=8.)
        mat = np.eye(4)
        mat[:3,:3] = Rotation.from_quat(T[3:7]).as_matrix()
        mat[:3,3] = T[:3]
        V = torch.as_tensor(np.linalg.inv(mat),dtype=torch.float32,device="cuda")[None]
        image,alpha,_ = gsplat.rasterization(*cloud[:5],V,K[None],W,H,packed=False,eps2d=.09*(H/480.)**2,
                      near_plane=.05,render_mode="RGB+ED",sh_degree=3,backgrounds=V.new_full((1,3),.05))
        z = torch.where(alpha[0,:,:,0]>=.5,image[0,:,:,3],0.).cpu().numpy()
        ok = valid&(z>0.)&(abs(z-target)<=.10)
        results.append((int(valid.sum()),int(ok.sum()),int((valid&(z==0.)).sum())))
    counts = np.array(results).sum(0)
    view = np.array(results)
    before = min(q["nearest_index"] for q in coordinates)
    def fraction(g):
        return (100.*int(g[:,1].sum())/int(g[:,0].sum())) if len(g) and g[:,0].sum() else ""
    h = dict(scene=s,variant=c,width=W,points=len(all_points),writes=len(view),valid=counts[0],ok10_pct=fraction(view),
         miss_pct=100.*int(counts[2])/int(counts[0]),earliest_anchor_index=before,
         earlier_pct=fraction(view[:before]),later_pct=fraction(view[before:]),submaps=len(assignments),model=r["sha"])
    print(s,c,round(h["ok10_pct"],2),round(h["miss_pct"],2),before,len(view),flush=True)
    return coordinates,h


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    check,write = [],[]
    with torch.inference_mode():
        for s in ALL:
            for c in ("prior",*CONFIGS):
                if c in HIGH and s=="plant_3":
                    continue
                report = run(s,c)
                if report is not None:
                    a,b = report
                    check.extend(a)
                    write.append(b)
    publish(PUB,"world",check)
    publish(PUB,"sensors",write)
