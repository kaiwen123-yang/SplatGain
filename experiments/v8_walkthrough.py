"""A synchronized RGB and depth inspection of two public maps. No interpolated view is scored."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation,RotationSpline
import torch

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments.v8_footage import write
from experiments.v8_surface import field
from experiments.v8_panel import dot
from experiments.v8_store import init,gpu
from splatgain.v8_deploy import observations

sys.path.append(str(Path(os.environ["BASE"])/"paperkit"))
FPS=24
SECONDS=(14,18,12,30)
W,H=1920,1080
NAME="SplatGain-v8-map-tour.mp4"
P=ROOT/"release"/NAME
INK="#0c202b"
TEAL="#78debe"
LIGHT="#f7f8f4"
MUTE="#b6cdd0"
GOLD="#f6c487"
LINE="#335061"
BLACK="#11151b"
POINTS=((.30,[253,198,110]),(.8,[246,136,96]),(1.45,[217,84,116]),
        (2.,[132,88,160]),(3.2,[55,128,167]),(4.4,[45,171,171]),(5.5,[124,217,185]))
LUT=np.array([np.interp(np.arange(6001)/1000.,[x for x,_ in POINTS],[v[k] for _,v in POINTS])
              for k in range(3)]).T.round().astype('u1')
LUT[0]=[17,21,27]


def palette(z):
    return LUT[np.where(z>0.,np.rint(z*1000.).clip(1,6000),0).astype('i')]


def interpolated(t,n):
    rot=Rotation.from_matrix(t[:,:3,:3])
    arc=(rot[:-1].inv()*rot[1:]).magnitude()
    length=np.linalg.norm(np.diff(t[:,:3,3],axis=0),axis=1)
    scale=np.r_[0.,np.cumsum(length+.6*arc)]
    assert np.all(np.diff(scale)>0.)
    s=np.linspace(0,scale[-1],n)
    q=np.tile(np.eye(4),(n,1,1))
    q[:,:3,3]=PchipInterpolator(scale,t[:,:3,3])(s)
    q[:,:3,:3]=RotationSpline(scale,rot)(s).as_matrix()
    assert np.allclose(q[[0,-1]],t[[0,-1]],atol=1.e-8,rtol=0.)
    assert np.isfinite(q).all() and np.allclose(np.linalg.det(q[:,:3,:3]),1.)
    r=Rotation.from_matrix(q[:,:3,:3])
    return q,float(length.sum()),float(np.degrees((r[:-1].inv()*r[1:]).magnitude()).max())


def path2d(t):
    p=t[:,:3,3].copy()
    p-=p.mean(0)
    values=np.linalg.svd(p,full_matrices=False)[2][:2].T
    # Fix the signs of principal components for a deterministic display.
    for axis in range(2):
        col=values[:,axis]
        if col[np.argmax(abs(col))]<0:
            col*=-1
    xy=p@values
    xy-=.5*(xy.min(0)+xy.max(0))
    xy*=min(414/max(1.e-7,np.ptp(xy[:,0])),184/max(1.e-7,np.ptp(xy[:,1])))
    xy+=np.array([1622,348])
    return [tuple(map(int,v))for v in np.rint(xy)]


def sheet(s,meas,nq,num,n):
    img=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(img)
    for x,system,color in ((24,"GOFusion",GOLD),(678,"SplatGain",TEAL)):
        write(d,x,32,system,29,color,"en")
        write(d,x+619,32,"上排颜色     /     下排深度",20,MUTE,False,"rm")
    d.line((1340,20,1340,1045),fill=LINE,width=2)
    write(d,1376,40,"SPLATGAIN   /   MAP TOUR",21,TEAL,"en")
    write(d,1870,40,f"{num:02d}   /   04",21,MUTE,"en","rm")
    write(d,1376,105,"fr1 / "+s[2:],51,LIGHT,"en")
    write(d,1377,166,f"{n} 个建图时刻    ·    相同的写入相机",25,MUTE)
    d.line((1376,207,1870,207),fill=LINE,width=2)
    write(d,1376,231,"沿轨迹重绘",23,TEAL,True)
    write(d,1870,231,"主平面投影",19,MUTE,False,"rm")
    write(d,1376,470,"插值相机只作可视化，未用于评分。",23,LIGHT)
    d.line((1376,506,1870,506),fill=LINE,width=2)
    write(d,1376,550,f"另取 {nq} 个有参考的评价视角",26,LIGHT,True)
    write(d,1376,604,"实测读图",20,MUTE)
    for i,(a,c) in enumerate((("GOFusion",GOLD),("SplatGain",TEAL))):
        write(d,1730+i*144,604,a,23,c,"en","rm")
    for j,(k,label) in enumerate((("ok10_pct","10 cm 命中"),("close_pct","过近比例"),("miss_pct","缺失比例"),("psnr","PSNR"))):
        y=652+46*j
        write(d,1376,y,label,24,LIGHT)
        for i,a in enumerate(("go","odds")):
            v=float(meas[a][k])
            write(d,1730+144*i,y,f"{v:.2f}"+("%" if k!="psnr"else " dB"),22,LIGHT,"en","rm")
    d.line((1376,835,1870,835),fill=LINE,width=2)
    write(d,1376,871,"轴向深度     /     米",23,LIGHT,True)
    grad=np.linspace(.3,5.5,482)
    img.paste(Image.fromarray(np.repeat(palette(grad)[None],23,axis=0)),(1383,911))
    for z in (.3,1.,2.,3.,4.,5.5):
        x=1383+481*(z-.30)/5.20
        write(d,x,956,f"{z:g}",17,MUTE,"en","mm")
    d.rectangle((1381,987,1402,1008),fill=BLACK,outline=MUTE)
    write(d,1416,997,"未覆盖    ·    色带两端截断",20,MUTE)
    write(d,24,1059,"TUM RGB-D    /    CC BY 4.0     ·     SplatGain v8     ·     160 × 120 writes     /     640 × 480 render",17,MUTE,"en")
    write(d,1318,1059,"播放速度与建图时间无关",19,LIGHT,False,"rm")
    return img


def page(ending=False):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    d.rectangle((95,102,109,171),fill=TEAL)
    write(d,135,131,"SPLATGAIN    /    V8                    RGB-D     ·     3D GAUSSIAN SPLATTING",30,TEAL,"en")
    if not ending:
        write(d,94,351,"两张地图，同一条相机路径",71,LIGHT,True)
        write(d,96,509,"左侧 GOFusion，右侧 SplatGain。每帧从最终三维高斯重新渲染。",39,LIGHT)
        write(d,96,592,"上排看颜色和边缘，下排看深度断层。黑色表示该视点没有覆盖。",39,MUTE)
        write(d,96,675,"连续画面使用插值相机。右侧数据来自另外 81 个真实评价时刻。",39,MUTE)
        write(d,94,931,"TUM    /    DESK        DESK2        XYZ        ROOM",33,TEAL,"en")
    else:
        write(d,94,310,"这些结果可以怎样使用",55,LIGHT,True)
        write(d,96,440,"来自验证组编号 1 的冷启动进程。两边使用同一组相机和原期望深度读法。",35,LIGHT)
        write(d,96,516,"插值只改变观察位置与方向。轨迹小图按主轴投影，不能量取通道宽度。",35,MUTE)
        write(d,96,592,"观测、轨迹与地图来自公开开发录像。影片未评价单板速度与导航表现。",35,MUTE)
        write(d,96,731,"TUM RGB-D Benchmark    /    CC BY 4.0",31,TEAL,"en")
        write(d,96,806,"J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers",26,LIGHT,"en")
        write(d,96,881,"cvg.cit.tum.de/data/datasets/rgbd-dataset     ·     creativecommons.org/licenses/by/4.0/",25,MUTE)
        write(d,96,945,"Changes include pose interpolation, paired rendering, depth colours and annotations.",24,MUTE,"en")
    return im


def prepare(s):
    assert s in TUM
    n=TUM.index(s)
    entries=[v for v in read(ROOT/"results/validation.csv")if v["rep"]=="1"and v["scene"]==s]
    assert len(entries)==2 and all(int(v["foreign"])==int(v["unknown"])==0 for v in entries)
    assert len({v["camera"]for v in entries})==len({v["writes"]for v in entries})==1
    row,=[v for v in entries if v["arm"]=="odds"]
    p=ROOT/"validation/1/odds"/f"{int(row['position']):04d}"/"tracker/mav0"
    assert sha(p/"gt_trajectory.csv")==row["camera"]
    t=observations(p)[0]
    assert len(t)==int(row["writes"])
    q,length,turn=interpolated(t,FPS*SECONDS[n])
    source={k:field(s,k,"1") for k in ("go","odds")}
    scores={k:v[1] for k,v in source.items()}
    nq=int(scores["go"]["views"])
    assert nq==int(scores["odds"]["views"])
    base=sheet(s,scores,nq,n+1,len(t))
    return q,path2d(q),base,source,dict(scene=s,rep=1,queries=nq,writes=len(t),frames=len(q),
                     path_m=length,max_step_deg=turn,go_ok10=int(scores["go"]["ok10"]),
                     odds_ok10=int(scores["odds"]["ok10"]),valid=int(scores["go"]["valid"]))


@torch.inference_mode()
def render(record,indices):
    path,xy,base,systems,_=record
    v=gpu(np.linalg.inv(path[indices]))
    K=gpu([[525.,0,320.],[0,525.,240.],[0,0,1.]]).repeat(len(v),1,1)
    shape=torch.empty((len(v),480,640,0),device="cuda")
    ctx=(K,v,shape,None,None,None,None,torch.zeros(len(v),device="cuda",dtype=torch.bool))
    pictures=[]
    for k in ("go","odds"):
        depth,rgb=dot(systems[k][0],ctx,"mix_rgb")
        assert torch.isfinite(depth).all() and (depth>=0).all()
        pictures.append((rgb.cpu().numpy(),palette(depth.cpu().numpy())))
    for j,i in enumerate(indices):
        im=base.copy()
        for x,(colour,z) in zip((24,678),pictures,strict=True):
            im.paste(Image.fromarray(colour[j]),(x,63))
            im.paste(Image.fromarray(z[j]),(x,555))
        d=ImageDraw.Draw(im)
        d.line(xy,fill="#435e6d",width=3)
        if i:
            d.line(xy[:i+1],fill=TEAL,width=3)
        x,y=xy[i]
        d.ellipse((x-8,y-8,x+8,y+8),fill=GOLD,outline=INK,width=2)
        d.line((1376,1040,1870,1040),fill=LINE,width=6)
        d.line((1376,1040,1376+494*(i+1)/len(path),1040),fill=TEAL,width=6)
        yield im


def build():
    init()
    cv2.setNumThreads(1)
    part=P.with_suffix(".building.mp4")
    assert not P.exists() and not part.exists()
    command=["ffmpeg","-v","error","-nostdin","-n","-f","rawvideo","-s","1920x1080","-pix_fmt","rgb24",
             "-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p",
             "-crf","17","-threads","3","-movflags","+faststart",str(part)]
    ledger=[]
    with subprocess.Popen(command,stdin=subprocess.PIPE)as proc:
        def hold(image,amount):
            data=image.tobytes()
            for _ in range(amount*FPS):
                proc.stdin.write(data)
        hold(page(),5)
        current=5*FPS
        for s in TUM:
            item=prepare(s)
            start=current
            for j in range(0,len(item[0]),4):
                ix=np.arange(j,min(j+4,len(item[0])))
                for im in render(item,ix):
                    proc.stdin.write(im.tobytes())
                    current+=1
            assert current-start==item[-1]["frames"]
            ledger.append(dict(first=start,end=current,**item[-1]))
            print(ledger[-1],flush=True)
        hold(page(True),6)
        proc.stdin.close()
        assert proc.wait()==0
    assert current==(5+sum(SECONDS))*FPS
    part.replace(P)
    save("tour_scenes",ledger)


def verify():
    cv2.setNumThreads(1)
    stream,=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",P]))["streams"]
    assert (stream["width"],stream["height"],stream["avg_frame_rate"])==(W,H,"24/1")
    assert stream["codec_name"]=="h264"and stream["pix_fmt"]=="yuv420p"
    f=cv2.VideoCapture(str(P))
    ledger=read(ROOT/"results/tour_scenes.csv")
    assert sum(int(r["queries"])for r in ledger)==81 and sum(int(r["writes"])for r in ledger)==418
    frames=0
    moving=0
    last=None
    while True:
        ok,a=f.read()
        if not ok:
            break
        assert a.shape==(H,W,3) and a[::12,::12].std()>10.
        if FPS*5<=frames<FPS*(5+sum(SECONDS)):
            current=a[70:1035:8,25:1318:8].copy()
            if last is not None and not np.array_equal(current,last):
                moving+=1
            last=current
        frames+=1
    f.release()
    assert frames==int(stream["nb_frames"])==FPS*(5+sum(SECONDS)+6)
    assert moving>=sum(SECONDS)*FPS-4
    save("tour",[dict(name=NAME,frames=frames,moving=moving,fps=FPS,seconds=frames/FPS,
                      bytes=P.stat().st_size,sha256=sha(P))])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        jobs={"movie":(set(),"v8_walkthrough",["build"],["release/"+NAME,"results/tour_scenes.csv"]),
              "verify":({"movie"},"v8_walkthrough",["check"],["results/tour.csv"])}
        run("tour",jobs,1)
    else:
        {"build":build,"check":verify}[sys.argv[1]]()
