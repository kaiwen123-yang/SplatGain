"""Lay out the measured camera sequence as legible, synchronized research plates."""
from functools import lru_cache
from io import BytesIO
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

NAME="SplatGain-v8-fr1-review.mp4"
KEYS=("expected","band_ray")
W,H,FPS=1920,1080,12
INK="#102634"
PAPER="#f4f6f3"
TEAL="#006859"
MUTED="#415a67"
RED="#b04432"
PALETTE=np.array([[227,233,233],[79,130,131],[215,94,36],[49,119,194],[143,72,158]],dtype="u1")
DIFF=np.array([[227,233,233],[195,207,209],[124,153,159],[0,151,108],[198,60,44]],dtype="u1")
X=(68,688,1308)
COLUMNS=544
BAND={"expected":"期望深度","band_ray":"同图分段读出"}


@lru_cache(maxsize=1)
def face():
    import pymupdf
    return pymupdf.Font("china-s").buffer


@lru_cache(maxsize=60)
def font(size,strong):
    if strong=="en":
        return ImageFont.truetype("DejaVuSans-Bold.ttf",size)
    return ImageFont.truetype(BytesIO(face()),size)


def write(draw,x,y,text,size,color=INK,strong=False,align="lm",limit=None):
    f=font(size,strong)
    stroke=1 if strong is True else 0
    bb=draw.textbbox((x,y),text,font=f,anchor=align,stroke_width=stroke)
    if min(bb[0],bb[1])<0 or bb[2]>=W or bb[3]>=H or (limit and bb[2]-bb[0]>limit):
        raise ValueError((text,bb,limit))
    draw.text((x,y),text,anchor=align,font=f,fill=color,stroke_width=stroke,stroke_fill=color)


def picture(im,arr,j,y):
    im.paste(Image.fromarray(arr).resize((COLUMNS,408),Image.Resampling.LANCZOS),(X[j],y))


def legend(draw,x,y,color,title):
    draw.rounded_rectangle((x,y-10,x+20,y+10),radius=3,fill=tuple(color))
    write(draw,x+29,y,title,23,MUTED)


def panel(item,method,n,label):
    images,masks,counts=item
    r=counts[method]
    im=Image.new("RGB",(W,H),PAPER)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,67),fill=INK)
    write(d,68,34,"SPLATGAIN  /  V8",27,"#8fe0c7","en")
    write(d,448,34,"TUM  fr1 / "+r["scene"][2:],27,"white","en")
    write(d,960,32,BAND[method],29,"#c5efe3",True,"mm")
    write(d,1308,33,label,26,"white")
    write(d,1852,34,f'{r["position"]:02d} / {n:02d}',25,"white","en","rm")
    for j,title in enumerate(("参考彩色图","GOFusion","SplatGain   /   odds 11")):
        write(d,X[j],96,title,29,INK,True if j==0 else "en")
        picture(im,images[j],j,119)
    a,b=masks[method]
    diff=np.zeros_like(a)
    diff[a>0]=1
    diff[(a==1)&(b==1)]=2
    diff[(a>1)&(b==1)]=3
    diff[(a==1)&(b>1)]=4
    write(d,68,562,"相对外部",27,INK,True)
    write(d,612,562,f'+{r["fixed"]:,}      −{r["broken"]:,}',26,TEAL,"en","rm",384)
    picture(im,DIFF[diff],0,595)
    for j,(name,v)in enumerate(zip(("go","odds"),(a,b),strict=True),1):
        write(d,X[j],562,"10 cm 命中",26,MUTED)
        write(d,X[j]+COLUMNS,562,f'{100*r[name+"_ok10"]/r["valid"]:.2f}%',34,TEAL,"en","rm")
        picture(im,PALETTE[v],j,595)
    legend(d,68,1041,DIFF[3],"修好")
    legend(d,198,1041,DIFF[4],"改坏")
    write(d,612,1041,f'有效深度  {r["valid"]:,}',23,MUTED,False,"rm")
    for j,(i,title)in enumerate(((1,"正确"),(2,"过近"),(3,"过远"),(4,"缺失"),(0,"无参考"))):
        legend(d,688+145*j,1041,PALETTE[i],title)
    write(d,1852,1041,"播放节奏与建图耗时无关",23,MUTED,False,"rm")
    return im


def front(number,eyebrow,title):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    d.rectangle((90,81,105,154),fill="#7adaba")
    write(d,135,100,"SPLATGAIN   /   V8",28,"#91dfc9","en")
    write(d,135,144,eyebrow,27,"#a8bec8")
    write(d,1826,119,number,31,"#b5cdd3","en","rm")
    write(d,90,269,title,60,"white",True,limit=1728)
    d.line((90,942,1830,942),fill="#48616b",width=2)
    write(d,90,991,"机器人 RGB-D 三维高斯建图    /    公开开发数据    /    2026.12.31",25,"#c3d3db")
    write(d,1825,991,"github.com/kaiwen123-yang/SplatGain",25,"#91dfc9","en","rm")
    return im,d


def intro():
    im,d=front("01 / 07","原始输入与最终输出","同一条路线，建成的地图差在哪里？")
    for j,(num,text)in enumerate((("4","段公开 TUM 录像"),("418","次实际建图写入"),("81","个单独评分视角"))):
        x=94+j*590
        write(d,x,453,num,100,"#8de3c6","en")
        write(d,x,569,text,38,"white",True)
    write(d,94,731,"上排对比彩色图。下排显示同一相机的误差以及相对外部的修好与改坏。",35,"#e2edf0")
    write(d,94,819,"先按原始期望深度逐张播放。再固定两份地图，对两边同时换一种深度读法。",34,"#b6cbd3")
    return im


def advantage(item,method):
    q=item[2][method]
    return 100*(q["fixed"]-q["broken"])/q["valid"]


def section(s,items,number):
    im,d=front(f"0{number} / 07","独立评分视角   ·   依照录制顺序","TUM  fr1 / "+s[2:])
    changes=[advantage(item,"expected")for item in items]
    write(d,92,391,"每个评分视角的 10 cm 命中率差",36,"#f0f6f6",True)
    write(d,1824,392,"SplatGain 减 GOFusion    /    百分点",31,"#b6cbd3",False,"rm")
    dx=1718/len(changes)
    zero=746
    scale=min(230/max(10.,max(changes)),82/max(1.,-min(changes)))
    d.line((95,zero,1820,zero),fill="#80a1a8",width=2)
    for i,v in enumerate(changes):
        left=int(96+i*dx)
        top=int(zero-v*scale)
        d.rectangle((left,min(top,zero),int(left+dx*.80),max(top,zero)),
                    fill="#7adaba"if v>=0 else "#fa9472")
    write(d,94,880,f"共 {len(items)} 个视角，改善 {sum(v>0 for v in changes)} 个，退步 {sum(v<0 for v in changes)} 个",32,"white")
    write(d,1825,880,f"范围   {min(changes):+.2f}   至   {max(changes):+.2f}",31,"#b6cbd3",False,"rm")
    return im


def result(totals):
    im,d=front("06 / 07","顺序固定   ·   四段等权","换读法会改变两套地图的差距")
    x=(94,648,1108,1544)
    for j,title in enumerate(("深度读法","GOFusion","SplatGain","差距")):
        write(d,x[j],411,title,34,"#b7ccd3",True if j in (0,3)else"en")
    for i,(a,b,_)in enumerate(totals):
        y=523+i*131
        write(d,x[0],y,BAND[KEYS[i]],43,"white",True)
        for j,val in enumerate((f"{a:.2f}%",f"{b:.2f}%",f"{b-a:+.2f}"),1):
            write(d,x[j],y,val,51,"#8de3c6"if j==2 else"white","en")
    write(d,94,808,"第 0 轮的实际地图。两次读取使用同一相机、同一几何文件及同一颜色。",32,"#c6dce1")
    write(d,94,878,"差距单位为百分点。改变读法不计作训练收益。机载实时速度尚未验证。",32,"#c6dce1")
    return im


def credits():
    im,d=front("07 / 07","数据与复核","从交付文件重新计算每张图")
    lines=["对照使用相同的 160 × 120 建图输入，原始评估为 640 × 480。",
           "分段读出按深度分组，在权重最大的区段内合并各高斯沿射线最可能的深度。",
           "只展示公开 TUM fr1。视频包含缩放、重建结果、逐像素误差与并列比较。"]
    for i,t in enumerate(lines):
        write(d,94,397+i*82,t,32,"#ebf4f5")
    write(d,94,701,"TUM RGB-D Benchmark    /    CC BY 4.0",32,"#8de3c6","en")
    write(d,94,768,"J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers",29,"white","en")
    write(d,94,846,"cvg.cit.tum.de/data/datasets/rgbd-dataset     ·     creativecommons.org/licenses/by/4.0/",26,"#c6dce1")
    return im


def render(sections,totals,destination):
    if destination.exists():
        raise FileExistsError(destination.name)
    partial=destination.with_suffix(".building.mp4")
    args=["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24",
          "-s","1920x1080","-r",str(FPS),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p",
          "-preset","veryfast","-crf","17","-threads","3","-movflags","+faststart",str(partial)]
    schedule=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE)as proc:
        def emit(image,frames,kind,scene="",method="",index=0):
            start=schedule[-1]["end"]if schedule else 0
            schedule.append(dict(first=start,end=start+frames,kind=kind,scene=scene,method=method,position=index))
            content=image.tobytes()
            for _ in range(frames):
                proc.stdin.write(content)
        emit(intro(),5*FPS,"intro")
        for n,(s,items)in enumerate(sections,2):
            emit(section(s,items,n),3*FPS,"section",s)
            for i,q in enumerate(items,1):
                emit(panel(q,"expected",len(items),"完整顺序"),9,"sequence",s,"expected",i)
            for name,fun,label in (("maximum",max,"本段差值最大"),("minimum",min,"本段差值最小")):
                i=fun(range(len(items)),key=lambda j:advantage(items[j],"expected"))
                for key in KEYS:
                    emit(panel(items[i],key,len(items),label),30,name,s,key,i+1)
        emit(result(totals),5*FPS,"summary")
        emit(credits(),6*FPS,"credit")
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("failed to encode the measured views")
    partial.replace(destination)
    return schedule
