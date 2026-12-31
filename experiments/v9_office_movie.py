"""Silent paired office review from the exact 16 primary full-width files. No interpolated images."""
from itertools import islice
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v8_store import init
from experiments.v8_footage import (write,picture,legend,INK,PAPER,TEAL,RED,MUTED,PALETTE,DIFF,X,COLUMNS,FPS,W,H)
from experiments.v9_office_score import (load,artifacts,targets,slots,geometry,validate,OPEN,library)
from experiments.v9_office_boundary import COMMIT
from experiments.v9_render import project,light

TITLE="SplatGain-v9-office-depth.mp4"
DEST=ROOT/"release"/TITLE
SENSORS=("clean","noise")
LABELS={"clean":"干净写入","noise":"加噪测深"}
GROUPS="0123"
COLS=("go","mass")


def background(k,title,label):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    d.rectangle((87,71,99,163),fill="#70dabc")
    write(d,129,93,"SPLATGAIN     /     V9",28,"#86debf","en")
    write(d,129,145,label,28,"#c5d6db")
    write(d,1827,113,k,31,"#aecdd1","en","rm")
    write(d,87,247,title,58,"white",True,limit=1740)
    d.line((87,952,1833,952),fill="#507782",width=2)
    write(d,87,995,"ICL-NUIM   /   Office Room      ·      640 × 480      ·      2027.01.01",24,"#bbd7d6")
    write(d,1829,995,"独立地图读回，播放速度与建图耗时无关",23,"#bbd7d6",False,"rm")
    return im,d


def intro():
    im,d=background("01   /   07","近看两厘米，地图还准吗？","同一房间的四条轨迹    /    三维高斯地图独立重画")
    for j,(label,note)in enumerate((
        ("01   保持相机与颜色不变","两套系统各自读入 574 个写入时刻。第二次只把写入深度换成官方含噪版本。"),
        ("02   回到 116 个保留视角","上排显示同一份参考与两份真实终图。下排检查预测深度和干净测量相差多少。"),
        ("03   对照同一条射线","两边都用分段射线读图。绿色差分代表自研图正确，红色代表外部正确。"))):
        y=385+j*193
        write(d,93,y,label,39,"#8fe6c6",True)
        write(d,94,y+68,note,33,"white",limit=1710)
    return im


def interlude(path,rows):
    im,d=background(f"0{int(path)+2}   /   07","轨迹 "+path+"    /    同一组相机重复两次","上半段干净测深，下半段为加噪重建")
    write(d,100,381,"每个视角中，两厘米以内的有效读数占比",37,"#f0f8f5",True)
    write(d,1825,381,"GOFusion",29,"#e99574","en","rm")
    write(d,1609,381,"SplatGain",29,"#83e3bf","en","rm")
    for j,tag in enumerate(SENSORS):
        anchors=[r for r in rows if r["sensor"]==tag]
        y=456+j*223
        write(d,102,y+67,LABELS[tag],33,"white",True)
        for mark in (0,50,100):
            yy=y+(100-mark)*1.5
            d.line((386,yy,1819,yy),fill="#4a6873",width=2)
            write(d,367,yy,str(mark)+"%",24,"#bdd7dc",False,"rm")
        for a,color in (("go","#ee9b78"),("mass","#80e4be")):
            positions=[(390+i*1423/(len(anchors)-1),y+150.-150.*v[a+"_ok2"]/v["valid"])
                       for i,v in enumerate(anchors)]
            d.line(positions,fill=color,width=5)
            for x0,y0 in positions:
                d.ellipse((x0-5,y0-5,x0+5,y0+5),fill=color)
    write(d,100,893,"同一横坐标代表同一视角。每次都从该条件独立保存的地图生成。",29,"#c0d6db")
    return im


def slide(views,masks,r,n):
    im=Image.new("RGB",(W,H),PAPER)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,68),fill=INK)
    write(d,68,34,"SPLATGAIN  /  V9",27,"#8fe0c7","en")
    write(d,480,34,"Office    /    "+r["path"],27,"white","en")
    write(d,955,32,LABELS[r["sensor"]],30,"#9ef1cf"if r["sensor"]=="clean"else"#ffbea3",True,"mm")
    write(d,1308,33,"评价相机",26,"white")
    write(d,1852,34,f'{r["position"]:02d}   /   {n:02d}',25,"white","en","rm")
    for j,name in enumerate(("参考彩色图","GOFusion","SplatGain   /   mass")):
        write(d,X[j],97,name,28,INK,True if not j else "en")
        # Projection uses positive fy. Undo the common row flip only after scoring.
        picture(im,views[j][::-1],j,119)
    a,b=(v[::-1]for v in masks)
    diff=np.where(a,1,0).astype("u1")
    diff[(a==1)&(b==1)]=2
    diff[(a>1)&(b==1)]=3
    diff[(a==1)&(b>1)]=4
    write(d,68,562,"两厘米差分",26,INK,True)
    write(d,612,562,f'+{r["fixed"]:,}     −{r["broken"]:,}',25,TEAL,"en","rm",358)
    picture(im,DIFF[diff],0,595)
    for j,name in enumerate(COLS,1):
        write(d,X[j],562,"2 cm",29,MUTED,"en")
        write(d,X[j]+97,562,f'{100*r[name+"_ok2"]/r["valid"]:.2f}%',32,TEAL,"en")
        write(d,X[j]+COLUMNS,562,f'10 cm    {100*r[name+"_ok10"]/r["valid"]:.2f}%',25,MUTED,"en","rm")
        picture(im,PALETTE[masks[j-1][::-1]],j,595)
    legend(d,68,1041,DIFF[3],"仅自研正确")
    legend(d,267,1041,DIFF[4],"仅外部正确")
    for j,(i,title)in enumerate(((1,"正确"),(2,"过近"),(3,"过远"),(4,"缺失"),(0,"无参考"))):
        legend(d,688+148*j,1041,PALETTE[i],title)
    write(d,1852,1041,"下排统一为 2 cm 阈值",23,MUTED,False,"rm")
    return im


def closing(rows):
    im,d=background("06   /   07","十厘米内有提升，细看却会反转","固定全宽、同相机、同读法    /    四条轨迹等权")
    for x,name in zip((100,500,935,1390),("写入与容差","GOFusion","SplatGain","差值，百分点"),strict=True):
        write(d,x,362,name,31,"#cadde0","en"if x in (500,935)else True)
    for i,(tag,threshold)in enumerate((("clean",10),("noise",10),("clean",2),("noise",2))):
        def ratio(a,j):
            q=[r for r in rows if r["sensor"]==tag and r["path"]==j]
            return 100*sum(r[a+"_ok"+str(threshold)]for r in q)/sum(r["valid"]for r in q)
        x,y=[mean(ratio(a,j)for j in GROUPS)for a in COLS]
        col="#91e5c7" if y>=x else"#ffab8e"
        y0=469+99*i
        write(d,100,y0,LABELS[tag]+f"   {threshold} cm",36,"white",True)
        for pos,text,value in ((500,f"{x:.2f}%","white"),(935,f"{y:.2f}%",col),(1390,f"{y-x:+.2f}",col)):
            write(d,pos,y0,text,44,value,"en")
    write(d,95,886,"窄结构与外观仍有差距。预先登记的九项联合条件通过 0 / 8。",31,"#c9dfe2")
    return im


def credits():
    im,d=background("07   /   07","数据与复算","公开合成数据    /    不含实采走廊或训练图像")
    lines=("A. Handa, T. Whelan, J. McDonald and A. J. Davison, ICRA 2014",
           "ICL-NUIM Office Room    /    Scene by Jaime Vives Piqueres",
           "www.doc.ic.ac.uk/~ahanda/VaFRIC/office_room.html",
           "CC BY 3.0    /    creativecommons.org/licenses/by/3.0/")
    for i,line in enumerate(lines):
        write(d,92,362+76*i,line,32,"white"if i<2 else"#94e5d0","en",limit=1700)
    write(d,92,742,"评分后将各栏统一还原为原图行序并缩放。两套地图分别从文件渲染并标注误差。",30,"#e5eff2")
    write(d,92,833,"github.com/kaiwen123-yang/SplatGain     /     docs/V9_OFFICE_RESULTS.md",28,"#8fe6c6","en")
    return im


@torch.inference_mode()
def observations(j,m,proof):
    _,items,external,_=artifacts((j,m,640))
    models=load({"mass":items["mass"]},external)
    ray=library()
    sequence=targets(j,proof)
    records=[]
    while batch:=list(islice(sequence,4)):
        ctx=geometry(batch)
        k,V,c,d,valid,_,_,absent=ctx
        assert not absent.any()
        ids=light.angular(k[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        renders={a:project(models[a],ctx,ray,ids)for a in COLS}
        for i in range(len(batch)):
            r=dict(path=j,sensor=m,position=len(records)+1,valid=int(valid[i].sum()))
            masks=[]
            images=[c[i].cpu().numpy()]
            for a in COLS:
                z,pic=renders[a]
                value=z[i,:,:,1].double()
                delta=value-d[i]
                live=(value>0.)&valid[i]
                ok=live&(delta.abs()<=.02)
                near=live&(delta<-.02)
                far=live&(delta>.02)
                miss=valid[i]&~live
                assert torch.equal(ok|near|far|miss,valid[i])
                masks.append((ok.long()+2*near.long()+3*far.long()+4*miss.long()).byte().cpu().numpy())
                images.append(pic[i].cpu().numpy())
                for key,flag in (("ok2",ok),("ok10",live&(delta.abs()<=.1)),("near2",near),("far2",far),("miss",miss)):
                    r[a+"_"+key]=int(flag.sum())
                r[a+"_sse"]=int((c[i].float()-pic[i].float()).square().sum(dtype=torch.double))
            a,b=masks
            r.update(fixed=int(((a>1)&(b==1)).sum()),broken=int(((a==1)&(b>1)).sum()))
            assert r["fixed"]-r["broken"]==r["mass_ok2"]-r["go_ok2"]
            records.append((images,masks,r))
    for a in COLS:
        old,=[q for q in read(ROOT/"results/v9_office_read.csv")if q["sensor"]==m and q["path"]==j and
              q["reader"]=="band_ray"and q["width"]=="640"and q["arm"]==a]
        assert all(sum(row[2][a+"_"+k]for row in records)==int(old[k])for k in ("ok2","ok10","miss","sse"))
    assert len(records)==len(slots(j)[1])
    return records


def build():
    init()
    proof=validate(COMMIT)
    assert json.loads(OPEN.read_text())==proof and not DEST.exists()
    temp=DEST.with_suffix(".forming.mp4")
    cmd=["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1920x1080","-r",str(FPS),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p",
         "-preset","veryfast","-crf","16","-threads","3","-movflags","+faststart",str(temp)]
    timeline=[]
    frames=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE)as output:
        def emit(im,length,kind,path="",mode="",position=0):
            start=timeline[-1]["end"]if timeline else 0
            timeline.append(dict(first=start,end=start+length,kind=kind,path=path,sensor=mode,position=position))
            raw=im.tobytes()
            for _ in range(length):
                output.stdin.write(raw)
        emit(intro(),FPS*8,"intro")
        for j in GROUPS:
            both=[observations(j,m,proof)for m in SENSORS]
            rows=[v[2]for r in both for v in r]
            frames.extend(rows)
            emit(interlude(j,rows),FPS*4,"path",j)
            for sequence in both:
                for imgs,masks,row in sequence:
                    emit(slide(imgs,masks,row,len(sequence)),8,"view",j,row["sensor"],row["position"])
            print("verified source images",j,len(rows),flush=True)
        emit(closing(frames),FPS*8,"summary")
        emit(credits(),FPS*7,"credit")
        output.stdin.close()
        if output.wait():
            raise RuntimeError("office video encoding failed")
    temp.replace(DEST)
    save("v9_movie_views",frames)
    save("v9_movie_order",timeline)


def verify_movie():
    cv2.setNumThreads(1)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",DEST]))
    v,=info["streams"]
    assert v["codec_name"]=="h264"and v["pix_fmt"]=="yuv420p" and v["avg_frame_rate"]=="12/1"
    assert (v["width"],v["height"])==(1920,1080)
    end=0
    for q in read(ROOT/"results/v9_movie_order.csv"):
        assert int(q["first"])==end and end<int(q["end"])
        end=int(q["end"])
    video=cv2.VideoCapture(str(DEST))
    n=0
    while True:
        ok,frame=video.read()
        if not ok:
            break
        assert frame.shape==(1080,1920,3)and frame[::12,::12].std()>10.
        n+=1
    video.release()
    assert n==end==int(v["nb_frames"])==FPS*39+232*8
    save("v9_movie",[dict(name=TITLE,frames=n,fps=FPS,seconds=n/FPS,bytes=DEST.stat().st_size,sha256=sha(DEST))])


def queue():
    assert not json.loads((ROOT/"receipts/v9_office_score.json").read_text())["failed"]
    assert (ROOT/"receipts/v9_office_boundary.exit").read_text().strip()=="0"
    jobs={"build":(set(),"v9_office_movie",["build"],["release/"+TITLE,"results/v9_movie_views.csv",
          "results/v9_movie_order.csv"]),"check":({"build"},"v9_office_movie",["check"],["results/v9_movie.csv"])}
    run("v9_office_movie",jobs,1)


if __name__=="__main__":
    os.umask(0o077)
    sys.path.append(str(Path(os.environ["BASE"])/"paperkit"))
    if not sys.argv[1:]:
        queue()
    else:
        {"build":build,"check":verify_movie}[sys.argv[1]]()
