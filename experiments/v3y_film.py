"""Film of actual TUM readouts. Public RGB-D only. No private sensor images or layouts."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import sys
import os
import subprocess as sp
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import torch
import cv2
from experiments.v3w_data import BASE, DOMAIN, SCENES, EXTRA, read, publish, digest
from experiments.v3l_score import query_list, field, render, measured
from experiments.v3w_quality import planes
from splatgain.v3x_compact import unpack

PUB = Path(__file__).resolve().parents[1]/"results/v3y"
FONTS = Path(os.environ.get("FONTS",Path(os.environ["COR"])/"indoor_check_1219/fonts"))
W,H,RATE = 1600,900,12
PAPER,INK,MUTED,BLUE,GREEN,RED,LINE = "#f5f6f8","#102b44","#4a5b6c","#155991","#007861","#ae481e","#ccd5df"
ORDER = tuple(SCENES)+("3_cabinet","2_pioneer_slam3")
CASES = {("1_desk2",279):"桌面与屏幕边缘",("1_room",159):"房间里的多层遮挡",
         ("2_desk",1439):"原版曾发生的整帧偏移"}
NAMES = ("original","go","ddd","analytic","peer","learned")


@lru_cache(maxsize=90)
def font(size,bold=False):
    return ImageFont.truetype(str(FONTS/("msyhbd.ttc" if bold else "msyh.ttc")),size)


def label(d,p,txt,size=22,fg=INK,bold=False,anchor="lm",limit=None):
    size = int(size)
    while limit and d.textlength(txt,font=font(size,bold))>limit:
        size -= 1
    if size<13:
        raise ValueError("too much text for the image")
    d.text(p,txt,fill=fg,font=font(size,bold),anchor=anchor)


def get_field(root,s,arm):
    external = arm=="go"
    src = root/"external"/s if external else root/"maps"/s/(arm+"_0")
    g,sha,track,writes = field(src,external)
    d = root/f"scores/{s}/{arm}_0"
    q, = read(d/"summary.csv")
    assert q["map_sha"]==sha and q["track"]==track and int(q["writes"])==writes
    return g,{int(x["index"]):x for x in read(d/"per_view.csv")},track


def compact(d):
    h, = read(d/("seal.csv" if (d/"seal.csv").exists() else "sealed.csv"))
    p = d/"field.sg16"
    assert h["sha"]==digest(p)
    g = planes(torch.from_numpy(unpack(p.read_bytes())).cuda())
    return g,{int(x["index"]):x for x in read(d/"views.csv")},h["track"]


def material(s):
    extra = s in EXTRA
    first = BASE/("transfer" if extra else "run")
    stage = "planar_fit" if s=="2_pioneer_slam3" else "depth"
    root = BASE/"dense_fit"/stage if extra else DOMAIN["smooth"]
    def get(p):
        os.chdir(p)
        query_list.cache_clear()
        return dict(query_list(s))
    old,current = get(first),get(root)
    assert list(old)==list(current)
    maps = dict(original=get_field(first,s,"anchor"),go=get_field(root,s,"go"),ddd=get_field(root,s,"anchor"))
    if extra:
        maps.update(analytic=compact(root/"maps"/s/"compact"),peer=get_field(root,s,"fusion"),
                    learned=compact(root/"maps"/s/"learned"))
    else:
        shared = BASE/f"delivery/shared3/{s}"
        maps.update(analytic=compact(shared/"direct"),peer=compact(shared/"pool_11"),
                    learned=compact(shared/"attention_11"))
    assert len({maps[a][2] for a in NAMES[1:]})==1
    assert all(set(maps[a][1])=={i for i,q in current.items() if q.pose is not None} for a in NAMES)
    return old,current,maps


def partition(s):
    return "额外场景" if s in EXTRA else "开发序列" if s.startswith("1_") else "训练来源"


def title(s):
    return "fr"+s[0]+" / "+s[2:].replace("_"," ")


def draw(s,i,src,record,frames):
    image = Image.new("RGB",(W,H),PAPER)
    d = ImageDraw.Draw(image)
    d.rectangle((0,0,12,87),fill=BLUE)
    label(d,(34,46),title(s),36,INK,True,limit=695)
    label(d,(754,45),partition(s),23,BLUE,True)
    label(d,(1055,45),f"配对帧   {i:04d}",24,MUTED)
    label(d,(1560,45),f"{frames:03d}   /   368",26,INK,True,"rm")
    d.line((32,89,1568,89),fill=LINE,width=2)
    d.line((32,89,32+1536*frames/368,89),fill=BLUE,width=3)
    labels = ["留出实拍","原轨迹 · DDD","修订轨迹 · GOFusion","修订轨迹 · DDD",
              "紧凑解析","普通融合" if s in EXTRA else "同参池化 · 11","紧凑注意力 · 11","相对解析的逐像素变化"]
    for k,(name,arr) in enumerate(zip(labels,src,strict=True)):
        x,y = 32+388*(k%4),140+342*(k//4)
        color = BLUE if k in (5,6) and s not in EXTRA else INK
        label(d,(x,y-24),name,21,color,True,limit=235 if k in range(1,7) else 368)
        if 1<=k<=6:
            val = record[NAMES[k-1]+"_pct"]
            label(d,(x+368,y-24),f"{val:.2f}%",22,INK,True,"rm")
        image.paste(Image.fromarray(cv2.resize(arr,(368,276),interpolation=cv2.INTER_AREA)),(x,y))
    d.line((32,779,1568,779),fill=LINE,width=2)
    label(d,(32,810),"有效深度内的 10 cm 正确率",22,INK,True)
    label(d,(436,810),f"新增正确   {record['fix']:,}",22,GREEN,True)
    label(d,(785,810),f"新增错误   {record['harm']:,}",22,RED,True)
    net = record["net"]
    label(d,(1566,810),f"净变化   {net:+,}   像素",23,GREEN if net>=0 else RED,True,"rm")
    note = "柜体采用双向深度图优化" if s=="3_cabinet" else "大厅采用轮式平台平面约束" if s=="2_pioneer_slam3" else "后五组共用修订相机"
    label(d,(32,861),note+"    ·    未命中计错    ·    绿色为新修复，橙色为新增错误",19,MUTED)
    label(d,(1566,861),"TUM RGB-D    /    Sturm et al.    /    CC BY 4.0",17,MUTED,False,"rm")
    return image


@torch.inference_mode()
def sequence(s,start,limit=None):
    old,current,maps = material(s)
    count = 0
    for i,q in current.items():
        if q.pose is None:
            continue
        rows = dict(scene=s,index=i,view=start+count+1,split=partition(s))
        truth = np.rint(q.rgb*255.).astype("u1")
        pics = [truth]
        masks = {}
        valid,gt,_ = measured(q)
        assert np.array_equal(q.depth,old[i].depth) and np.array_equal(q.rgb,old[i].rgb)
        rows["valid"] = len(gt)
        for a in NAMES:
            field_,table,_ = maps[a]
            rgb,z = render(field_,old[i] if a=="original" else q)
            ref = table[i]
            good = (z[valid]>0.)&(np.abs(z[valid]-gt)<=.10)
            sse = np.square(truth.astype("i4")-rgb).sum(dtype="i8")
            if not (len(gt)==int(ref["valid"]) and good.sum()==int(ref["ok10"]) and sse==int(ref["sse"])):
                raise ValueError((s,i,a,len(gt),good.sum(),ref["ok10"],sse,ref["sse"]))
            rows[a+"_pct"] = 100.*good.mean()
            masks[a] = good
            pics.append(rgb)
        A,B = masks["analytic"],masks["learned"]
        change = np.zeros_like(truth)
        change[:] = [20,35,52]
        delta = np.where(A&B,1,0)
        delta[~A&B] = 2
        delta[A&~B] = 3
        change[valid] = np.array([[57,78,99],[183,198,210],[4,208,144],[244,107,41]],"u1")[delta]
        rows["fix"],rows["harm"] = int((~A&B).sum()),int((A&~B).sum())
        rows["net"] = rows["fix"]-rows["harm"]
        assert rows["net"]==int(B.sum())-int(A.sum())
        rows["delta_pp"] = 100.*rows["net"]/len(gt)
        count += 1
        yield draw(s,i,pics+[change],rows,start+count),rows
        if limit and count>=limit:
            break
    print("matched",s,count,"of",len(current),flush=True)


def pilot():
    folder = BASE/"tmp/pilot"
    folder.mkdir(parents=True,exist_ok=True)
    for s in ("1_desk","3_cabinet","2_pioneer_slam3","2_desk"):
        img,stats = next(sequence(s,0,1))
        print(s,stats,flush=True)
        img.save(folder/f"{s}.jpg",quality=92)


if __name__=="__main__" and sys.argv[1]=="pilot":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.052)
    cv2.setNumThreads(1)
    pilot()
def chapter(code,heading,intro,rows,note):
    img = Image.new("RGB",(W,H),PAPER)
    d = ImageDraw.Draw(img)
    d.rectangle((0,0,17,H),fill=BLUE)
    label(d,(82,82),"SPLATGAIN     /     RGB-D  3DGS                                         "+code,25,BLUE,True)
    label(d,(80,178),heading,52,INK,True,limit=1460)
    label(d,(83,263),intro,28,MUTED,False,limit=1438)
    for i,(head,value,text) in enumerate(rows):
        y = 349+i*119
        d.line((82,y,1512,y),fill=LINE,width=2)
        label(d,(85,y+54),head,25,INK,True,limit=280)
        label(d,(393,y+54),value,32,BLUE,True,limit=345)
        label(d,(770,y+54),text,24,MUTED,limit=739)
    label(d,(85,826),note,21,MUTED,limit=1420)
    return img


def scene_break(s,phase):
    extra = s in EXTRA
    checked = "额外场景" if extra else "室内开发数据" if s.startswith("1_") else "学习来源 · 非泛化证据"
    item = chapter("场景   "+str(phase).zfill(2)+" / 09",title(s),checked,[
        ("原相机","DDD","同一组直接几何更新，展示原相机估计下的结果。"),
        ("修订相机","GOFusion  /  DDD","独立外部系统和自研直接更新采用相同的修订相机。"),
        ("读回终图","SG16","解析和注意力都用相同写图时刻。颜色只由写入帧拟合。")],
        "额外场景有意保留失跟和恢复失败。下排中间展示普通融合。" if extra else
        "池化模型的学习参数量相同。11 是示例种子，三种子的均值另列。")
    return item


def story():
    yield chapter("01    /    观察范围","机器人地图变准，是谁的贡献？",
        "九段 TUM RGB-D 序列。每个画面都来自已保存地图和留出的真实相机。",[
        ("修订轨迹","66.06 → 79.56%","固定 DDD，在四段 fr1 上只改变相机轨迹。"),
        ("同轨迹强对照","81.71 → 82.05%","间隔 3 的紧凑解析与注意力，注意力为三种子均值。"),
        ("同参数池化","82.06%","注意力没有超过这个对照。需要进一步分清收益来源。")],
        "百分数为参考深度有效位置中绝对误差不超过 10 cm 的比例。漏面计错。所有数字是开发实验。"),7*RATE
    rows,focus = [],{}
    low,high = None,None
    for j,s in enumerate(ORDER):
        yield scene_break(s,j+1),2*RATE
        start = len(rows)
        for img,r in sequence(s,start):
            rows.append(r)
            key = (s,r["index"])
            if key in CASES:
                focus[CASES[key]] = img.copy(),r
            if s.startswith("1_"):
                if low is None or low[1]["delta_pp"]>r["delta_pp"]:
                    low = img.copy(),r
                if high is None or high[1]["delta_pp"]<r["delta_pp"]:
                    high = img.copy(),r
            yield img,3
        print("decoded source",s,len(rows)-start,flush=True)
    assert len(rows)==368 and len(focus)==3 and len(set((q["scene"],q["index"]) for q in rows))==368
    assert [sum(q["split"]==s for q in rows) for s in ("开发序列","训练来源","额外场景")]==[81,206,81]
    publish(PUB,"film_views",rows)
    focus["开发数据中提升最多的视角"] = high
    focus["开发数据中退步最多的视角"] = low
    details = []
    for key,(img,r) in focus.items():
        d = ImageDraw.Draw(img)
        d.rectangle((0,0,W,87),fill=INK)
        label(d,(32,44),key,30,"#ffffff",True)
        label(d,(1568,44),title(r["scene"])+f"   /   配对帧  {r['index']}   /   {r['delta_pp']:+.3f} 个百分点",
              24,"#e4f4ff",True,"rm",970)
        details.append(dict(focus=key,**r))
        yield img,5*RATE
    publish(PUB,"film_focus",details)
    yield chapter("02    /    交叉复核","相机、旧高斯和新面要分开验证",
        "四段 fr1，各 18 个窗口。在原始观测上人为增加误差，以下为固定世界坐标的后续读出。",[
        ("只做相机修正","65.11 → 65.11%","无注入条件下，保持存量高斯不动，世界系地图没有变化。"),
        ("把旧面向前移 14 cm","60.69 → 64.23%","只修旧面，保留其他高斯。每个窗口都有实际重渲染。"),
        ("相机偏移并缺面","70.51 / 70.71%","联立求解略弱于先求相机再编辑。联立的独立价值仍待证。")],
        "子图为 160×120 的受控干预。不能和前面 640×480 的真实留出评价直接比较。"),7*RATE
    yield chapter("03    /    失效案例","实采走廊的读出规则改变了排名",
        "同一路线三次留出、1,158 个评价时刻，含 6 次未定位。每折总点数不超过 125 万。",[
        ("分层读出","34.82 → 31.98%","只改尺度和透明度，分层 10 cm 正确率下降。"),
        ("整体合成","4.58 → 19.39%","仍用同样的两份前景几何，改成一次整体光学合成。"),
        ("九锚分别渲染","38.05%","保持原图不变，可见深度加权取中位。该收益属于读图。")],
        "这里只公开粗粒度统计。没有使用私有视频、室内地图或采集轨迹作画面。"),7*RATE
    yield chapter("04    /    性能边界","两轮计时不支持同质十倍加速",
        "D57，四段 fr1，每段每方法独立进程三次。以各段中位数之和作比较。",[
        ("第一批","5.90 倍","注意力 11 相对 GOFusion。84 次均观测到其他 GPU 进程。"),
        ("第二批","3.34 倍","另一批 84 次有 35 次检测到其他 GPU 进程。"),
        ("第二批图像质量","0.474 / 0.516","学习版与 GOFusion 的 SSIM。学习版几何更准，SSIM 更低。")],
        "不含相机配准。这些测量不能用于推断 Jetson Orin NX 的实时性和能耗。"),7*RATE
    yield chapter("05    /    来源与读法","SplatGain   ·   实验记录",
        "TUM RGB-D SLAM Dataset and Benchmark   /   J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, 2012",[
        ("数据许可","CC BY 4.0","cvg.cit.tum.de/data/datasets/rgbd-dataset"),
        ("处理方式","RGB-D → 3DGS","原始图像缩放展示。重建图、配对差异和数字由本项目计算。"),
        ("复核入口","results/v3y","film_views.csv 保存逐视角读数。详细对照见 docs/IROS_SYSTEM.md。")],
        "creativecommons.org/licenses/by/4.0/       ·       github.com/kaiwen123-yang/SplatGain"),6*RATE


def produce():
    tmp = BASE/"tmp/sg-comparison.mp4"
    ff = ["ffmpeg","-loglevel","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24",
          "-s",f"{W}x{H}","-r",str(RATE),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p",
          "-threads","4","-preset","medium","-crf","20","-movflags","+faststart",str(tmp)]
    n = 0
    with sp.Popen(ff,stdin=sp.PIPE) as p:
        with p.stdin:
            for img,count in story():
                blob = img.tobytes()
                for _ in range(count):
                    p.stdin.write(blob)
                n += count
        assert p.wait()==0
    assert 0<tmp.stat().st_size<95000000
    sp.run(["ffmpeg","-nostdin","-v","error","-xerror","-threads","3","-i",tmp,"-f","null","-"],check=True)
    decoded = sp.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                             "-show_entries","stream=nb_read_frames","-of","csv=p=0",tmp])
    assert int(decoded)==n
    out = PUB/"comparison.mp4"
    tmp.replace(out)
    publish(PUB,"film",[dict(frames=n,fps=RATE,width=W,height=H,seconds=n/RATE,
                             bytes=out.stat().st_size,sha=digest(out),scenes=9,valid=368)])
    print("film",n,n/RATE,out.stat().st_size,digest(out),flush=True)


if __name__=="__main__" and sys.argv[1]=="produce":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    cv2.setNumThreads(1)
    produce()
