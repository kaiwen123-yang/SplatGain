"""Build the comparison table directly from published, split-specific numeric receipts."""
from PIL import Image,ImageDraw
from experiments.v3y_film import PUB,read,publish,label,INK,BLUE,GREEN,RED,LINE,MUTED

METRIC = ("ok10_pct","edge10_pct","mae_cm","miss_pct","psnr","ssim","lpips")
XS = (710,916,1130,1322,1500,1695,1884)


def comparison():
    records = []
    def row(panel,tag,src,arm,mode=""):
        r, = [q for q in read(PUB.parent/src) if q["arm"]==arm and q.get("split","dev")=="dev"
              and q.get("mode","")==mode and q.get("fold","0")=="0"]
        records.append(dict(panel=panel,name=tag,source=src,arm=arm,mode=mode,
                            **{k:float(r[k]) for k in METRIC}))
    for arm,tag in (("go","GOFusion"),("ddd","直接几何  DDD"),("snet","v3s"),("tnet","v3t"),
                    ("joint","v3u"),("pool","v3u  同参 MLP"),("vjoint","v3v")):
        row(1,tag,"v3v/macros.csv",arm)
    for arm,tag in (("go","GOFusion"),("fusion","普通融合"),("anchor","直接几何  DDD")):
        row(2,tag,"v3v/smooth_control_macro.csv",arm)
    for arm,tag in (("direct","紧凑解析"),("pool","v3w  同参池化"),("attention","v3w  注意力")):
        row(2,tag,"v3x/shared3_macro.csv",arm)
    for arm,tag in (("pool","v3y  同参池化"),("external","v3y  屏蔽反馈训练"),
                    ("attention","v3y  注意力"),("blind","v3y  同权重清零")):
        row(2,tag,"v3y/feedback_summary.csv",arm)
    for a,tag in (("limit_ddd","限额  DDD"),("limit_full","限额  全部重算"),("ddd","完整  DDD"),("full","完整  全部重算")):
        for k,name in (("native","原读出"),("weighted","九锚")):
            row(3,tag+"  ·  "+name,"v3y/local.csv",a,k)
    return records


def create():
    rows = comparison()
    publish(PUB,"comparison",rows)
    panels = ["A    原始估计轨迹    /    TUM fr1 四段，81 个视角",
              "B    离线修订轨迹    /    同一批 81 个视角",
              "C    真实走廊    /    同一路线三折，1,158 个评价时刻"]
    height = 230+3*68+len(rows)*51+209
    img = Image.new("RGB",(1960,height),"#ffffff")
    d = ImageDraw.Draw(img)
    d.rectangle((54,48,68,130),fill=BLUE)
    label(d,(96,74),"地图精度的变化来自哪一步？",44,INK,True)
    label(d,(98,133),"RGB-D  三维高斯建图     /     10 cm 与边缘列为正确率，未命中计错。几何和外观分别比较。",25,MUTED)
    label(d,(1891,79),"SplatGain    ·    v3v – v3y",27,BLUE,True,"rm")
    label(d,(1891,132),"2026.12.26     /     D57",22,MUTED,False,"rm")
    label(d,(72,196),"方法",26,INK,True)
    for x,h in zip(XS,["10 cm % ↑","边缘 % ↑","MAE cm ↓","漏面 % ↓","PSNR ↑","SSIM ↑","LPIPS ↓"],strict=True):
        label(d,(x,196),h,25,INK,True,"rm")
    y = 230
    for number,section in enumerate(panels,1):
        d.rectangle((49,y,1911,y+59),fill="#e5eef6" if number<3 else "#e1f1ed")
        label(d,(72,y+29),section,27,BLUE if number<3 else GREEN,True)
        y+=68
        for r in [m for m in rows if m["panel"]==number]:
            main = r["name"] in ("直接几何  DDD","紧凑解析","v3y  注意力","限额  全部重算  ·  九锚","完整  全部重算  ·  九锚")
            color = (BLUE if number<3 else GREEN) if main else INK
            label(d,(74,y+23),r["name"],25,color,main)
            for x,k,n in zip(XS,METRIC,(3,2,2,2,2,4,4),strict=True):
                label(d,(x,y+23),f"{r[k]:.{n}f}",25,color,main,"rm")
            d.line((55,y+48,1907,y+48),fill=LINE,width=1)
            y += 51
    for k,line in enumerate((
        "A、B 各段等权，学习方法为 11 / 29 / 47 三种子均值。B 的紧凑场按间隔 3、三步调色、SG16 读回。GOFusion 此处取原配对运行。",
        "C 按有效深度像素计权，含 6 次定位失败。全部重算指修订位姿后重新建立对应与融合，九锚只改变读图。不同区块不能直接排名。",
        "加粗用于标出可复核的对照链。当前结果没有证明学习反馈的必要性、同硬件资源优势或实时性。原始数据见同目录 comparison.csv。")):
        label(d,(70,y+40+k*47),line,23,MUTED,limit=1810)
    img.save(PUB/"comparison.png",optimize=True)
    print(img.size,len(rows))


if __name__=="__main__":
    create()
