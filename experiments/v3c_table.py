"""Single self-contained result table from measured paired runs."""
from argparse import ArgumentParser
from pathlib import Path
import math
from PIL import Image,ImageDraw
from experiments.v3b_report import read
from experiments.v3b_show import AQUA,GOLD,LIGHT,INK,CARD,LINE,SUB,put,fonts
from experiments.v3c_score import summarize,AXES,PERF

RESULT=Path('results/v3c/desk')
NAMES=['SplatGain','GOFusion']
GROUPS=[
 ('精度',[
  ('psnr_db','颜色峰值信噪比 PSNR ↑','dB',2,1,'diff'),
  ('ssim','结构相似性 SSIM ↑','',4,1,'diff'),
  ('lpips_squeeze','感知距离 LPIPS ↓','',4,-1,'diff'),
  ('hit_l1_cm','命中深度平均误差 ↓','cm',2,-1,'diff'),
  ('common_cm','共同命中深度误差 ↓','cm',2,-1,'diff'),
  ('ok2_pct','深度在 2 cm 内 ↑','%',2,1,'pp'),
  ('ok5_pct','深度在 5 cm 内 ↑','%',2,1,'pp'),
  ('edge2_pct','边缘在 2 cm 内 ↑','%',2,1,'pp'),
  ('miss_pct','漏面率 ↓','%',2,-1,'pp'),
  ('l1_miss1m_cm','计入漏面的深度误差 ↓','cm',2,-1,'diff')]),
 ('速度',[
  ('elapsed_s','建图程序总耗时 ↓','s',2,-1,'relative'),
  ('fps','建图吞吐量 ↑','帧/秒',2,1,'relative'),
  ('rgb_ms','单视角渲染 P50 ↓','ms',3,-1,'diff'),
  ('p95_ms','单视角渲染 P95 ↓','ms',3,-1,'diff')]),
 ('资源',[
  ('gpu_mib','建图峰值显存增量 ↓','MiB',0,-1,'relative'),
  ('rss_mib','进程峰值内存 RSS ↓','MiB',0,-1,'relative'),
  ('cpu_s','累计 CPU 时间 ↓','核秒',2,-1,'relative'),
  ('points','末图高斯数量','个',0,0,'relative'),
  ('map_mib','单份地图文件','MiB',2,0,'relative')])]


def evidence(root=RESULT):
    runs=read(root/'runs.csv')
    expected=list(summarize(runs))
    measured=read(root/'summary.csv')
    for a,b in zip(expected,measured,strict=True):
        assert a['method']==b['method']
        for k in AXES+PERF:
            if not math.isclose(a[k],float(b[k]),abs_tol=1e-8):
                raise ValueError('summary drift')
    return expected


def display(value,unit,digits):
    return f'{value:,.{digits}f}'+((' ' if unit!='%' else '')+unit if unit else '')


def contrast(a,b,unit,digits,metric):
    value=a-b
    if metric=='relative':
        return f'{100*value/b:+.1f}%'
    if metric=='pp':
        return f'{value:+.2f} 个百分点'
    return ('+' if value>=0 else '−')+display(abs(value),unit,digits)


def table(d):
    im=Image.new('RGB',(1920,1840),INK)
    p=ImageDraw.Draw(im)
    put(p,63,57,'SplatGain   /   GOFusion',37,AQUA,True,latin=True)
    put(p,1856,57,'真实序列对照     /     TUM  fr1/desk     ·     D54',29,SUB,True,'rm')
    put(p,60,139,'同一条相机轨迹，两套建图程序',60,LIGHT,True)
    put(p,64,222,'72 张相同 RGB-D 输入    ·    14 个留出视角    ·    640 × 480    ·    每种方法 4 次    ·    RTX PRO 6000 Blackwell',30,SUB)
    p.rounded_rectangle((53,277,1867,387),radius=12,fill='#203D4C')
    put(p,82,331,'项目',30,LIGHT,True)
    put(p,241,331,'实测指标',30,LIGHT,True)
    for j,(name,desc,col) in enumerate([('SplatGain','C7 + D5，32 步',AQUA),('GOFusion','完整积分，深度与法向，全局精修',GOLD)]):
        x=1044+j*380
        put(p,x,310,name,36,col,True,'rm',True)
        put(p,x,358,desc,22,SUB,False,'rm',limit=361)
    put(p,1827,313,'SplatGain 相对差值',30,LIGHT,True,'rm')
    put(p,1827,358,'以 GOFusion 为参照',22,SUB,False,'rm')
    y=427
    for group,items in GROUPS:
        start=y
        for j,(k,title,unit,dec,direction,metric) in enumerate(items):
            if j%2==0:
                p.rectangle((211,y-31,1867,y+31),fill='#112633')
            put(p,240,y,title,30,LIGHT,limit=470)
            left,right=[r[k] for r in d]
            delta=contrast(left,right,unit,dec,metric)
            dif=(left-right)*direction
            for x,val,col in [(1044,left,AQUA if dif>0 else LIGHT),(1424,right,GOLD if dif<0 else LIGHT)]:
                put(p,x,y,display(val,unit,dec),32,col,True,'rm',limit=310)
            put(p,1827,y,delta,30,AQUA if dif>0 else GOLD if dif<0 else SUB,True,'rm',limit=367)
            y+=64
        put(p,129,(start+y-64)/2,group,36,LIGHT,True,'mm')
        p.line((54,y-32,1866,y-32),fill=LINE,width=2)
    y=1663
    for j,msg in enumerate([
        '青色表示 SplatGain 较好，金色表示 GOFusion 较好。差值按未舍入读数计算。末图高斯数与文件大小只描述存储规模。',
        '精度取四次均值。颜色用各自渲染器，深度统一限幅和首次命中。漏面按 1 m 加罚。共同命中只算双方都画出的表面。',
        '速度与资源取四次中位数。总耗时含启动、建图、末尾优化和保存，排除共同跟踪与评分。渲染测 573 个视角到主机。',
        '同卡交替执行，均限 8 个 CPU 核。显存每 10 ms 采样并扣空闲值。此处只比较建图，未测独立跟踪或 Jetson 实时性。']):
        put(p,64,y+45*j,msg,25,SUB,limit=1800)
    return im


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    fonts(a.fonts)
    a.out.mkdir(exist_ok=True,parents=True)
    table(evidence()).save(a.out/'SplatGain-vs-GOFusion.png')
