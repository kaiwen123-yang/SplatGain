"""A silent, reproducible film from measured RGB-D holdouts and labeled simulation.

No image from the private route, the training sequences or ETH3D enters this file.
"""
import json
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
import math

import numpy as np
from PIL import Image,ImageDraw
import cv2
from experiments.v3y_film import label
from experiments.review_frames import (ROOT,WORK,OUT,TIMED,DIAGNOSTIC,FOCUS,
                                       DEV,read,publish,digest,classify)

W,H,RATE=1920,1080,15
BG="#101d28"
PANEL="#192c3c"
FG="#f5f5eb"
SOFT="#a6bdca"
FAINT="#486576"
GOLD="#f7c462"
GREEN="#50e1b7"
ORANGE="#ff8a56"
BLUE="#5eaffc"
PINK="#e497e5"
PALETTE=np.array([[23,38,50],[228,151,229],[255,138,86],[94,175,252],[111,156,152]],"u1")
COLS=(48,508,968,1428)
RGB_SIZE=(444,333)
NAMES={"go":"GOFusion · 全留帧","compact":"紧凑解析","au4":"射线联合网络"}
TRACKS={"raw":"原始 RGB-D 与公共估姿","fixed":"使用已有相机"}
CHAPTER={"raw":"01","fixed":"02","message":"03","synthetic":"04","sheets":"05"}
SPLIT={"raw":"418 次写图","fixed":"399 次写图","message":"399 次写图","synthetic":"48 次写图"}
FILM="SplatGain-Map-Review.mp4"


def text(d,x,y,value,sz=24,color=FG,strong=False,anchor="lm",limit=None):
    label(d,(x,y),str(value),sz,color,strong,anchor,limit)


def txt(d,x,y,s,sz=26,col=FG,strong=False,limit=438):
    text(d,x,y,s,sz,col,strong,limit=limit)


def page(title,chapter,note):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    text(d,48,40,"SPLATGAIN",28,GREEN,True)
    text(d,253,41,"/   RGB-D   ·   3D GAUSSIAN MAPPING",19,SOFT,True)
    text(d,1871,42,chapter,21,SOFT,True,"rm",780)
    text(d,46,109,title,43,FG,True,limit=1196)
    text(d,1870,111,note,24,GOLD,False,"rm",602)
    d.line((48,154,1871,154),fill=FAINT,width=2)
    return im,d


def cycle(im,n,total):
    d=ImageDraw.Draw(im)
    d.line((48,1055,1872,1055),fill=FAINT,width=4)
    d.line((48,1055,48+round(1824*n/total),1055),fill=GREEN,width=4)


def paste(im,x,y,q,*,region=None,categorical=False,size=RGB_SIZE):
    assert q.shape==(480,640,3) and q.dtype==np.uint8
    a=Image.fromarray(q)
    if region is not None:
        a=a.crop(region)
    a=a.resize(size,Image.Resampling.NEAREST if categorical else Image.Resampling.LANCZOS)
    im.paste(a,(x,y))


def data(r):
    d=r["domain"]
    assert ((d in ("message","raw","fixed") and r["scene"] in DEV) or
            (d=="synthetic" and r["scene"]=="move_1"))
    p=WORK/d/r["scene"]/(r["index"]+".npz")
    assert digest(p)==r["capture"]
    with np.load(p,allow_pickle=False) as f:
        example={k:f[k] for k in f.files}
    assert sha256(example["photo"].tobytes()).hexdigest()==r["shot"]
    valid=example["valid"]
    assert valid.sum()==int(r["valid"])
    for k,v in example.items():
        if k.endswith("_code"):
            arm=k[:-5]
            assert v.shape==valid.shape and np.array_equal(v>0,valid)
            for j,metric in enumerate(("miss","close","distant","ok10"),1):
                assert int((v==j).sum())==int(r[arm+"_"+metric])
    return example


def range_map(a):
    z=a["distance"]
    val=np.rint((1.-np.clip((z-.3)/4.2,0.,1.))*255.).astype("u1")
    color=cv2.applyColorMap(val,cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
    color[~a["valid"]]=PALETTE[0]
    return color


def delta_map(a,left,right):
    left,right=a[left+"_code"]==4,a[right+"_code"]==4
    lost=left&~right
    recovered=right&~left
    v=cv2.cvtColor(a["photo"],cv2.COLOR_RGB2GRAY)
    canvas=np.repeat((v[:,:,None]*.42+24.).astype("u1"),3,axis=2)
    canvas[~a["valid"]]=PALETTE[0]
    canvas[lost]=(255,138,86)
    canvas[recovered]=(80,225,183)
    return canvas,lost,recovered


def scene(s):
    return "fr1 / "+s[2:].replace("_"," ")


def legend(d):
    for j,(c,t) in enumerate(((GREEN,"10 cm 内"),(ORANGE,"过近"),(BLUE,"过远"),(PINK,"漏面"),(FAINT,"无有效参考"))):
        x=509+196*j
        d.rectangle((x,1005,x+18,1023),fill="#6f9c98" if j==0 else c)
        txt(d,x+29,1013,t,21,SOFT)
    text(d,1870,1013,"每个视角单独统计",21,SOFT,False,"rm")


def timed(r,index,total):
    domain=r["domain"]
    a=data(r)
    note=f"{scene(r['scene'])}    /    图像对 {int(r['index']):04d}"
    title=TRACKS[domain]+"   ·   "+SPLIT[domain]
    im,d=page(title,CHAPTER[domain]+"    /    05      TUM RGB-D      ·      第一次交付",note)
    txt(d,48,191,"留出相机",26,FG,True)
    paste(im,48,222,a["photo"])
    paste(im,48,602,range_map(a))
    txt(d,48,579,"实测深度    0.3 至 4.5 m 限色",21,SOFT)
    txt(d,48,969,f"{int(r['valid']):,} 个有效深度",23,FG,True)
    txt(d,48,1012,f"留出时刻   {index:02d}   /   {total}      不按实拍帧率",20,SOFT)
    for x,arm in zip(COLS[1:],TIMED,strict=True):
        txt(d,x,191,NAMES[arm],26,FG,True)
        paste(im,x,222,a[arm+"_rgb"])
        paste(im,x,602,PALETTE[a[arm+"_code"]],categorical=True)
        hit=100.*int(r[arm+"_ok10"])/int(r["valid"])
        close=100.*int(r[arm+"_close"])/int(r["valid"])
        txt(d,x,579,f"深度判定    ·    过近 {close:.2f}%",21,SOFT)
        txt(d,x,965,f"10 cm 命中   {hit:.2f}%",24,GREEN,True)
    legend(d)
    cycle(im,index,total)
    return im


def crop_box(changed):
    h,w=144,192
    # Deterministic argmax of the total changed-pixel count, first row then column on ties.
    c=cv2.integral(changed.astype("u1"),sdepth=cv2.CV_32S)
    block=c[h:,w:]-c[:-h,w:]-c[h:,:-w]+c[:-h,:-w]
    y,x=np.unravel_index(int(block.argmax()),block.shape)
    return (int(x),int(y),int(x)+w,int(y)+h)


def message(r,index,total,pinned=False):
    a=data(r)
    diff,loss,gain=delta_map(a,*DIAGNOSTIC)
    assert (loss.sum(),gain.sum())==(int(r["harmed"]),int(r["gained"]))
    box=crop_box(loss|gain)
    title="相同权重，打开跨块反馈后哪些位置变了？"
    key=r["scene"],int(r["index"])
    if pinned:
        assert key in FOCUS
        title="净损失最多的视角" if key==FOCUS[0] else "净恢复最多的视角"
    note=f"{scene(r['scene'])}    /    图像对 {int(r['index']):04d}"
    im,d=page(title,"03    /    05      TUM RGB-D      ·      条件替换实验      ·      种子 29",note)
    for j,(x,name,picture) in enumerate(zip(COLS,("实拍","关闭反馈","完整反馈","正确性变化"),
                                  (a["photo"],a["blank_29_rgb"],a["joint_29_rgb"],diff),strict=True)):
        txt(d,x,191,name,25,FG,True)
        paste(im,x,222,picture,categorical=j==3)
        coords=[x+round(box[0]*444/640),222+round(box[1]*333/480),
                x+round(box[2]*444/640),222+round(box[3]*333/480)]
        d.rectangle(coords,outline=GOLD,width=3)
        if j==0:
            patch="局部 192 × 144 像素"
        elif j==3:
            patch="同一区域的恢复和损伤"
        else:
            patch="同一区域的深度判定"
        txt(d,x,581,patch,21,SOFT)
        q=PALETTE[a[DIAGNOSTIC[j-1]+"_code"]] if j in (1,2) else picture
        paste(im,x,605,q,region=box,categorical=j>0)
    txt(d,48,973,"按变化像素最多的位置放大",21,SOFT)
    txt(d,48,1016,f"整帧统计    {index:02d}  /  {total}",21,SOFT)
    txt(d,508,973,f"错转对    +{int(r['gained']):,}",28,GREEN,True)
    txt(d,968,973,f"对转错    −{int(r['harmed']):,}",28,ORANGE,True)
    txt(d,1428,973,f"净变化    {int(r['net']):+,}",28,FG,True)
    text(d,508,1016,"局部深度判定     灰绿为命中     橙为过近     蓝为过远     紫为漏面     深色为无有效参考",20,SOFT)
    cycle(im,index,total)
    return im,box


def model_motion(r,index,total):
    a=data(r)
    im,d=page("板移走以后，原位置恢复成背景了吗？",
              "04    /    05      合成对照      ·      两次经过      ·      第二遍横偏 30 mm",
              f"人工真值     /     视角  {index}  共 {total} 个")
    txt(d,48,191,"目标颜色和深度",26,FG,True)
    paste(im,48,222,a["photo"])
    paste(im,48,602,range_map(a))
    txt(d,48,579,"深度色标与实拍部分相同",21,SOFT)
    txt(d,48,965,"新位置的绿色板 / 中央的细柱",22,FG)
    txt(d,48,1007,"只用具有身份标注的表面计数",21,SOFT)
    for x,arm,name in zip(COLS[1:],("union","stable","checked_repair"),
                          ("直接合并","只修旧面","相机修订与旧面处理"),strict=True):
        txt(d,x,191,name,25,FG,True)
        paste(im,x,222,a[arm+"_rgb"])
        classes=a[arm+"_code"]
        paste(im,x,602,PALETTE[classes],categorical=True)
        def pct(k):
            subset=a[k]&a["valid"]
            assert subset.any()
            return 100.*np.mean(classes[subset]==4)
        txt(d,x,579,f"原位置的背景命中    {pct('vacated'):.1f}%",22,GOLD,True)
        txt(d,x,965,f"新板    {pct('introduced'):.1f}%     细柱    {pct('thin'):.1f}%",22,FG,True)
    legend(d)
    cycle(im,index,total)
    return im


def sheets(r,index,total):
    # Use the same held view as the previous chapter and an identical crop in all four panels.
    a=data(r)
    i=int(r["index"])
    region=a["thin"]
    v,u=np.nonzero(region)
    x=max(0,min(384,int(.5*(u.max()+u.min()))-128))
    y=max(0,min(288,int(.5*(v.max()+v.min()))-96))
    rect=x,y,x+256,y+192
    im,d=page("正面命中以后，细柱两侧的背景还在吗？",
              "05    /    05      合成对照      ·      相同高斯槽总数",f"局部放大    /    视角  {index}  共 {total} 个")
    txt(d,48,191,"参考场景与目标身份",25,FG,True)
    paste(im,48,222,a["photo"],region=rect)
    target=np.full_like(a["photo"],[59,77,91])
    target[region]=[240,208,127]
    target[a["introduced"]]=[54,145,134]
    paste(im,48,602,target,region=rect,categorical=True)
    txt(d,48,579,"黄色为已知窄板，绿色为移动后的板",21,SOFT)
    txt(d,48,965,"标称宽度为 12、23、42 毫米",23,FG,True)
    txt(d,48,1011,"每根柱测 81 条截线，距边缘各 10 毫米",20,SOFT)
    board=ROOT/"sheets/checked/move_1"
    ref=np.rint(a["distance"].astype("d")*5000.)/5000.
    for x,name,t in zip(COLS[1:],("已有修复","等面积圆核","按边界区间重排"),
                         ("prior","round","physical"),strict=True):
        q,=[s for s in read(ROOT/"results/v3be/simulation.csv") if s["arm"]==t
             and s["test"]=="move_1" and s["mode"]=="checked"]
        path=board/(t+"_film.npz")
        assert digest(path)==q["image"]
        with np.load(path,allow_pickle=False) as b:
            rgb=b[f"rgb{i}"]
            z=b[f"z{i}"]
        if t=="prior":
            assert np.array_equal(a["checked_repair_depth"],z)
        code=classify(z,ref,a["valid"])
        details=board/(t+"_lines.csv")
        assert digest(details)==q["ruler"]
        rows=[v for v in read(details) if int(v["view"])==i]
        assert len(rows)==3 and sum(int(w["rows"]) for w in rows)==243
        passed=sum(int(w["three"]) for w in rows)
        prior=board/(t+"_views.csv")
        assert digest(prior)==q["table"]
        data_row=read(prior)[i]
        assert int(data_row["ok10"])==(code==4).sum()
        assert int(data_row["thin_ok"])==int((region&(code==4)).sum())
        assert int(data_row["sse"])==int(np.square(rgb.astype("i4")-a["photo"]).sum(dtype="i8"))
        txt(d,x,191,name,25,FG,True)
        paste(im,x,222,rgb,region=rect)
        paste(im,x,602,PALETTE[code],categorical=True,region=rect)
        hit=100.*int(data_row["thin_ok"])/int(data_row["thin_n"])
        txt(d,x,579,f"板面命中   {hit:.2f}%",22,GOLD,True)
        txt(d,x,965,f"中心和两侧同时命中   {passed} / 243",22,FG,True)
    legend(d)
    cycle(im,index,total)
    return im,rect


def strip_card():
    im,d=page("相同面积可以给出不同的轮廓","05    /    05     合成截线复核","四类变化    /    相机横偏 30 mm 并修正")
    table=read(ROOT/"results/v3be/cross_sections.csv")
    text(d,48,221,"三点命中率     ·     中心和两侧都需满足深度与遮挡关系",28,SOFT)
    tags=[("prior","原修复"),("round","等面积圆核"),("weak","缩短纵向"),("physical","按区间重排")]
    for j,w in enumerate((12,23,42)):
        x=48+j*620
        text(d,x,312,f"{w} 毫米",35,FG,True)
        for m,(k,n) in enumerate(tags):
            s,=[q for q in table if q["mode"]=="checked" and q["shift_mm"]=="30" and q["arm"]==k and int(q["width_mm"])==w]
            assert int(s["lines"])==2592
            p=float(s["three_pct"])
            y=395+m*88
            txt(d,x,y,n,20,SOFT,limit=142)
            d.rectangle((x+142,y-14,x+425,y+14),fill=FAINT)
            if p>0:
                d.rectangle((x+142,y-14,x+142+round(283*p/100.),y+14),fill=(GREEN if m==3 else GOLD))
            text(d,x+551,y,f"{p:.2f}%",24,FG,True,"rm")
    d.line((48,732,1872,732),fill=FAINT,width=2)
    text(d,48,792,"每档 2,592 条计划截线。四种配置共用细柱，不能当作独立的真实障碍物样本。",26,FG)
    text(d,48,869,"原有 7 像素三点命中率由 0.003% 到 56.62%，3 像素指标仍是 0。缩短纵向的控制也能恢复轮廓。",26,GOLD)
    text(d,48,952,"本段使用程序生成的平面。各向异性布局与紧凑解析程序的存储和时间须分别计算。",25,SOFT)
    return im


def splash(example):
    a=data(example)
    im,d=page("建图更快时，机器人看见的表面还准确吗？",
              "实验工作稿      /      D57 工作站      /      未实测 Jetson Orin NX","公开序列与合成诊断")
    text(d,48,228,"同一留出视角   ·   实拍、地图读出和逐像素误差",30,SOFT)
    for j,(q,desc) in enumerate(zip((a["photo"],a["au4_rgb"],PALETTE[a["au4_code"]]),
                                      ("TUM RGB-D 实拍","联合网络地图的颜色","同一张图的深度对错"),strict=True)):
        x=48+614*j
        paste(im,x,283,q,categorical=j==2,size=(596,447))
        text(d,x,779,desc,27,FG,True)
    text(d,48,862,"四段公开序列，每种设置展示第一轮全部 81 个留出时刻，按观测顺序播放。",30,FG,True)
    text(d,48,928,"颜色来自封存的地图。深度误差在原始 640 × 480 分辨率统计。画面经过缩放，播放速度与采集帧率无关。",24,SOFT)
    text(d,48,1000,"01  原始 RGB-D           02  已有相机           03  模型干预           04  移动物体           05  细柱截面",25,GREEN,True)
    return im


def timing_card(domain):
    table=ROOT/"results/v3aw/paired"
    records=read(table/(domain+"_summary.csv"))
    scores=read(table/(domain+"_scores.csv"))
    assert len(scores)==108 and len(records)==9
    count=sum(int(r["concurrent"]) for r in scores)
    im,d=page(TRACKS[domain]+"的四段结果",CHAPTER[domain]+"    /    05      各段独立三次      ·      九个程序",SPLIT[domain])
    text(d,48,220,"本节画面只用第一轮。下表按全部三轮计算，几何与外观在四段间等权。",28,SOFT)
    pos=(48,554,789,1026,1264,1516,1698,1870)
    for j,(x,k) in enumerate(zip(pos,("交付程序","进程秒","时间比","10 cm %","过近 %","漏面 %","SSIM","LPIPS"),strict=True)):
        text(d,x,320,k,25,SOFT,True,"lm" if j==0 else "rm")
    for i,arm in enumerate(TIMED):
        q,=[r for r in records if r["arm"]==arm]
        values=[NAMES[arm],f"{float(q['process_s']):.2f}",f"{float(q['ratio']):.2f}×",
                *[f"{float(q[k]):.2f}" for k in ("ok10_pct","close_pct","miss_pct")],
                *[f"{float(q[k]):.4f}" for k in ("ssim","lpips")]]
        y=424+i*105
        d.line((48,y-55,1872,y-55),fill=FAINT,width=2)
        for j,(x,s) in enumerate(zip(pos,values,strict=True)):
            text(d,x,y,s,34,GREEN if j==3 else FG,j in (0,3),"lm" if j==0 else "rm")
    d.line((48,692,1872,692),fill=FAINT,width=2)
    text(d,48,757,"进程时间先取段内中位数，再对四段求和。时间比为全留帧 GOFusion 的耗时除以本方法耗时。",25,FG)
    text(d,48,833,"原始轨的每次启动都重跑公共估姿，已有相机轨跳过这一步。外部程序还维护占用信息。",25,FG)
    text(d,48,910,f"本轨 108 次中有 {count} 次采到其他 GPU 进程。这里只展示三种代表设置，未测板端功耗和连续帧率。",25,GOLD)
    text(d,48,1013,"几何不只看 10 cm 命中。过近、漏面和 LPIPS 越低越好，SSIM 越高越好。",23,SOFT)
    return im


def credits():
    im,d=page("如何核对这段影片","SPLATGAIN      /      可复核实验","工作稿   ·   无音轨")
    info=[
      ("01 / 02","两个时间口径分开",
       "GOFusion 保留全部写入。紧凑解析不调用网络。射线联合程序含约 4,265 万参数，仅本组使用种子 11。"),
      ("03","开关反馈的配对对照",
       "本节使用另一套条件替换模型，种子 29。两个局部特写取自整帧净变化的一负一正两个极值。"),
      ("04 / 05","受控场景用于查错",
       "宽 12、23 和 42 毫米的平板由程序生成。相机改动与旧面处理合用，尚不能说明真实环境的改进。")]
    for i,(n,t,e) in enumerate(info):
        y=249+i*191
        text(d,48,y,n,32,GREEN,True)
        text(d,257,y,t,32,FG,True)
        text(d,257,y+64,e,25,SOFT,limit=1577)
        d.line((48,y+121,1872,y+121),fill=FAINT)
    text(d,48,820,"J. Sturm et al.   ·   TUM RGB-D Benchmark   ·   CC BY 4.0   ·   本片对公开图像缩放、裁切并标注",25,FG)
    text(d,48,882,"cvg.cit.tum.de/data/datasets/rgbd-dataset                creativecommons.org/licenses/by/4.0/",23,SOFT)
    text(d,48,982,"github.com/kaiwen123-yang/SplatGain      /      results/reel",29,GOLD,True)
    return im


def roster():
    raw=read(OUT/"raw.csv")
    cover,=[q for q in raw if q["scene"]=="1_room" and q["index"]=="319"]
    yield "lead",cover,105,splash(cover),None
    for domain in ("raw","fixed","message","synthetic"):
        rows=read(OUT/(domain+".csv"))
        for j,r in enumerate(rows,1):
            assert r["domain"]==domain
            crop=None
            if domain=="synthetic":
                im=model_motion(r,j,len(rows))
                duration=33
            elif domain=="message":
                pinned=(r["scene"],int(r["index"])) in FOCUS
                im,crop=message(r,j,len(rows),pinned)
                duration=99 if pinned else 8
            else:
                im=timed(r,j,len(rows))
                duration=10
            yield domain,r,duration,im,crop
        if domain in TRACKS:
            yield domain+"_summary",{},144,timing_card(domain),None
    simulations=read(OUT/"synthetic.csv")
    for j,r in enumerate(simulations,1):
        picture,box=sheets(r,j,len(simulations))
        yield "sheets",r,39,picture,box
    yield "sheets_summary",{},174,strip_card(),None
    yield "credits",{},165,credits(),None


def export():
    target=ROOT/"export"/FILM
    target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists()
    tmp=target.with_suffix(".part.mp4")
    p=subprocess.Popen(["ffmpeg","-y","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
       "-s",f"{W}x{H}","-r",str(RATE),"-i","-","-an","-vf","scale=out_color_matrix=bt709,format=yuv420p",
       "-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709","-c:v","libx264",
       "-threads","5","-preset","fast","-crf","16","-g","45","-movflags","+faststart",str(tmp)],
       stdin=subprocess.PIPE)
    records=[]
    frame=0
    try:
        for group,r,t,im,box in roster():
            source=im.tobytes()
            assert len(source)==W*H*3
            records.append(dict(section=group,start=frame,length=t,scene=r.get("scene",""),index=r.get("index",""),
                   views_sha=r.get("capture",""),frame_sha=sha256(source).hexdigest(),valid=r.get("valid",""),
                   gained=r.get("gained",""),harmed=r.get("harmed",""),net=r.get("net",""),
                   crop=" ".join(map(str,box)) if box is not None else ""))
            for _ in range(t):
                p.stdin.write(source)
            frame+=t
            if len(records)%20==0:
                print(group,len(records),frame,flush=True)
    finally:
        p.stdin.close()
        status=p.wait()
    assert status==0 and len(records)==264
    assert tmp.stat().st_size>0
    tmp.replace(target)
    publish(OUT,"timeline",records)
    print("wrote",frame,"frames",frame/RATE,flush=True)


def decode():
    path=ROOT/"export"/FILM
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams",
               "-of","json",str(path)]))
    stream,=meta["streams"]
    assert (stream["width"],stream["height"],stream["codec_name"],stream["r_frame_rate"])==(W,H,"h264","15/1")
    timeline=read(OUT/"timeline.csv")
    v=cv2.VideoCapture(str(path))
    count=0
    quality=[]
    examples={}
    for item,(group,r,t,im,box) in zip(timeline,roster(),strict=True):
        assert int(item["start"])==count and int(item["length"])==t and group==item["section"]
        assert item["frame_sha"]==sha256(im.tobytes()).hexdigest()
        if group in CHAPTER:
            examples[group]=examples.get(group,0)+1
        for k in range(t):
            ok,bgr=v.read()
            assert ok and bgr.shape==(H,W,3)
            if k==t//2:
                q=cv2.PSNR(np.asarray(im),bgr[:,:,::-1].copy())
                assert math.isfinite(q) and q>23.,(group,r.get("scene"),q)
                quality.append(q)
            count+=1
    assert not v.read()[0]
    v.release()
    assert int(stream["nb_frames"])==count and abs(float(stream["duration"])-count/RATE)<1.e-4
    assert examples=={"raw":81,"fixed":81,"message":81,"synthetic":8,"sheets":8}
    info=dict(name=FILM,sha=digest(path),bytes=path.stat().st_size,decoded=count,rate=RATE,
              width=W,height=H,panels=len(quality),min_encoding_psnr=min(quality),
              timeline=digest(OUT/"timeline.csv"))
    publish(OUT,"verification",[info])
    print(info,flush=True)


def sample(part,key):
    d=WORK/"layout"
    d.mkdir(exist_ok=True,parents=True)
    if part=="credits":
        im=credits()
    elif part=="sheets_summary":
        im=strip_card()
    elif part=="sheets":
        entries=read(OUT/"synthetic.csv")
        im=sheets(entries[key-1],key,len(entries))[0]
    else:
        mode="raw" if part=="lead" else part.removesuffix("_summary")
        rows=read(OUT/(mode+".csv"))
        if part=="lead":
            im=splash(next(q for q in rows if q["scene"]=="1_room" and q["index"]=="319"))
        elif part.endswith("_summary"):
            im=timing_card(mode)
        else:
            r=rows[key-1]
            if part=="message":
                im=message(r,key,len(rows),(r["scene"],int(r["index"])) in FOCUS)[0]
            elif part=="synthetic":
                im=model_motion(r,key,len(rows))
            else:
                im=timed(r,key,len(rows))
    im.save(d/(part+str(key)+".png"))


if __name__=="__main__":
    cv2.setNumThreads(1)
    action=sys.argv[1]
    if action=="film":
        export()
    elif action=="decode":
        decode()
    elif action=="sample":
        sample(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError(action)
