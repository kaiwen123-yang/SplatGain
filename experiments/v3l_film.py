"""Public comparison film. TUM is attributed. No private RGB, depth or trajectory is exported."""
import os,subprocess,sys
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import cv2
import numpy as np
from experiments.v3l_external import SCENES
from experiments.v3j_protocol import queries as foldqueries
from experiments.v3h_render import decode
from experiments.v3h_stream_report import read
from experiments.v3e_measure import read as unpack
from splatgain.v3.tum import pairs,role
from splatgain.stream import read_frames

PUB=Path(__file__).resolve().parents[1]/'results/v3l'
COR=Path(os.environ['COR'])
DATA=Path(os.environ['DATA'])
FONT=Path(os.environ.get('FONTS',COR/'indoor_check_1219/fonts'))
W,H=1440,960
BG='#0D192A'
WHITE='#F0F5FC'
TEXT='#B8C9DC'
MINT='#65E4CE'
GOLD='#FFC581'
STEEL='#829AB3'
RATE=12
TITLES=['fr1 / desk','fr1 / desk2','fr1 / room','fr1 / xyz','fr2 / desk','fr2 / xyz','fr3 / long office household']
METHODS=[('trace','v3l  关系 Transformer'),('split','v3k  分离式 Transformer'),('go','GOFusion'),
         ('direct','直接规则'),('pool','等参数 MLP')]
SITES=[(24+470*i,100+393*j) for j in [0,1] for i in range(3)]


@lru_cache(maxsize=60)
def font(size,bold=False):
    return ImageFont.truetype(str(FONT/('msyhbd.ttc' if bold else 'msyh.ttc')),size)


def label(draw,xy,s,size=22,color=WHITE,bold=False,anchor='lm'):
    draw.text(xy,s,fill=color,font=font(size,bold),anchor=anchor)


def canvas():
    im=Image.new('RGB',(W,H),BG)
    return im,ImageDraw.Draw(im)


def chapter(tag,title,bullet,rows):
    im,d=canvas()
    d.rectangle((66,95,76,170),fill=MINT)
    label(d,(106,130),tag,27,MINT,True)
    label(d,(68,253),title,58,WHITE,True)
    label(d,(69,349),bullet,30,TEXT)
    for j,(a,b) in enumerate(rows):
        y=480+j*94
        d.line((70,y-42,1370,y-42),fill='#314660',width=2)
        label(d,(74,y),a,27,GOLD,True)
        label(d,(353,y),b,27)
    label(d,(70,881),'SplatGain   /   v3l         RGB-D    •    3D Gaussian Splatting',22,STEEL)
    return im


def board(title,subtitle,num,total):
    im,d=canvas()
    label(d,(25,38),title,32,WHITE,True)
    label(d,(26,78),subtitle,19,TEXT)
    label(d,(1415,42),f'{num:03d}  /  {total:03d}',24,MINT,True,'rm')
    d.rectangle((1110,73,1415,78),fill='#28445B')
    d.rectangle((1110,73,1110+round(305*num/total),78),fill=MINT)
    return im,d


def card(im,d,i,name,img,value='',accent=False):
    x,y=SITES[i]
    d.rectangle((x,y+4,x+451,y+383),fill='#162A3E')
    label(d,(x+10,y+24),name,20,MINT if accent else WHITE,True)
    label(d,(x+442,y+24),value,19,GOLD,False,'rm')
    if img is not None:
        im.paste(Image.fromarray(img),(x,y+45))
    else:
        label(d,(x+226,y+202),'缺少参考位姿',25,TEXT,False,'mm')


def val(r):
    return f"10 cm 内   {100*int(float(r['ok10']))/int(float(r['valid'])):.1f}%"


def tum(idx):
    scene=SCENES[idx]
    root=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    paths={k:DATA/'scores'/scene/(k+('_0' if k in ('go','direct') else '_11')) for k,_ in METHODS}
    records={k:{int(r['index']):r for r in read(p/'per_view.csv')} for k,p in paths.items()}
    raw=[(i,frame) for i,(_,_,frame) in enumerate(pairs(root)[0]) if role(i,40)=='query']
    def reduce(x):return cv2.resize(x,(452,339),interpolation=cv2.INTER_AREA)
    for rank,(i,frame) in enumerate(raw,1):
        rgb=next(read_frames([frame],root)).rgb
        title=('开发检验' if idx<4 else '训练内回放')+'      '+TITLES[idx]
        im,d=board(title,f'第 {i} 帧    /    相同查询视角    /    自研方法每步 204 选 64    /    学习模型种子 11',rank,len(raw))
        card(im,d,0,'TUM RGB-D',reduce(np.rint(rgb*255).astype('u1')),'留出观测')
        for j,(k,name) in enumerate(METHODS,1):
            if i not in records[k]:
                card(im,d,j,name,None)
            else:
                with np.load(paths[k]/f'{i}.npz') as src:
                    card(im,d,j,name,reduce(src['rgb']),val(records[k][i]),k=='trace')
        label(d,(25,923),'分母为全部有效参考深度像素，漏面计错。未匹配到动捕的查询保留空位。',20,TEXT)
        label(d,(1415,923),'TUM RGB-D    /    Sturm et al.    /    CC BY 3.0',17,STEEL,False,'rm')
        yield im


def cell(z,ref):
    # Coarse success fractions only. No private channel or range is shown.
    valid=(ref>=300)&(ref<=8000)
    success=valid&(z>0)&(np.abs(z.astype('d')-ref*.001)<=.1)
    def blocks(x):return x.reshape(15,32,20,32).sum((1,3))
    count=blocks(valid)
    rate=blocks(success)/np.maximum(1,count)
    low=np.array([172,68,57])
    middle=np.array([254,202,120])
    high=np.array([49,204,183])
    rgb=middle+(low-middle)*np.maximum(0.,1.-rate*2)[:,:,None]+(high-middle)*np.maximum(0.,2*rate-1)[:,:,None]
    rgb[count<32]=[44,63,83]
    return cv2.resize(rgb.astype('u1'),(452,339),interpolation=cv2.INTER_NEAREST)


def corridor(n):
    keys=foldqueries(n)
    arms=METHODS+[('limit_trace','v3l  限额 125 万点')]
    base={k:COR/('limit' if k=='limit_trace' else 'maps')/str(n)/'vis'/k for k,_ in arms}
    rows={k:{int(p['index']):p for p in read(d/'scores.csv')} for k,d in base.items()}
    poses=np.load(COR/f'sg-v3k/center/splits/{n}/queries.npy')
    for pos,i in enumerate(keys,1):
        ref=unpack(COR/f'indoor_check_1219/reference/{i}.depth',(480,640),'<u2')
        status='缺定位，保留失败' if not np.isfinite(poses[i]).all() else '相同查询相机'
        im,d=board(f'整圈留出      第 {n} 圈     /     局部深度正确率',
                   f'第 {i} 帧    /    {status}    /    每格为 32 × 32 像素的统计，原始画面不公开',pos,len(keys))
        for j,(k,name) in enumerate(arms):
            _,depth=decode(base[k],i)
            card(im,d,j,name,cell(depth,ref),val(rows[k][i]),k=='trace')
        for j,(c,msg) in enumerate([('#AC4439','低'),('#FECA78','50%'),('#31CCB7','高'),('#2C3F53','参考稀少')]):
            x=[25,119,251,340][j]
            d.rectangle((x,914,x+23,934),fill=c)
            label(d,(x+32,924),msg,19,TEXT)
        label(d,(1415,924),'深度误差不超过 10 cm    /    同一走廊三次行走，轮流留出整圈',20,TEXT,False,'rm')
        yield im


def encode(path,frames):
    tmp=path.with_suffix('.pending.mp4')
    args=['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
          '-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','medium','-crf','25',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    count=0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for frame,repeats in frames:
            raw=frame.tobytes()
            for _ in range(repeats):
                p.stdin.write(raw)
                count+=1
        p.stdin.close()
        if p.wait():raise RuntimeError('encode failed')
    count2=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
          '-show_entries','stream=nb_read_frames','-of','csv=p=0',tmp]))
    if count!=count2:raise ValueError('dropped frames')
    tmp.replace(path)
    print(path.name,count,round(count/RATE,2),path.stat().st_size,flush=True)


def parts():
    yield chapter('SPLATGAIN   /   v3l      01','一次编辑，能否改善末图？','七段 TUM 实景与同一条走廊的三折整圈留出。',
            [('共同输入','每段冻结相机和写入时刻，留出 RGB-D 只在末图封存后评分。'),
             ('自研方法','204 个候选高斯，64 次真实编辑。选点和动作分别打分。'),
             ('外部基线','GOFusion 使用同一传感器流和位姿，点数及优化量不同。'),
             ('阅读方式','先看原始照片与五组渲染，再看三折走廊的局部误差分布。')]),RATE*6
    for j in range(7):
        for frame in tum(j):yield frame,3
    yield chapter('SPLATGAIN   /   v3l      02','三折走廊看哪里？','几何和画质分开评价。后续统计图只显示深度正确率。',
           [('目标圈','每折用另外两圈建图，不把被评估的一圈用作写图输入。'),
            ('颜色含义','青色表示局部多数像素命中，红色表示漏面或深度偏差。'),
            ('额外对照','右下角限制总点数，包括无深度纹理层。其他自研组为完整图。'),
            ('限制','定位失败保留为失败。三折共享走廊，不能算三个独立环境。')]),RATE*6
    for n in [1,2,3]:
        for frame in corridor(n):yield frame,1
    yield chapter('SPLATGAIN   /   v3l      03','关系会改变动作，稳定优势仍待证明','完整数值与消融见同目录 comparison.png 和逐序列结果。',
            [('开发检验','fr1 四段的平均深度误差与直接规则接近，MLP 略低。'),
             ('训练内回放','fr2 和 fr3 三段中，GOFusion 的平均深度误差更低。'),
             ('独立画质实验','三视角颜色融合改善四组方法，未改写任何几何深度。'),
             ('数据来源','TUM RGB-D  ·  J. Sturm et al.  ·  IROS 2012  ·  CC BY 3.0')]),RATE*7


if __name__=='__main__':
    cv2.setNumThreads(1)
    if '--preview' in sys.argv:
        im=next(tum(1))
        im.resize((960,640)).save(COR/'preview.jpg',quality=89)
    else:
        encode(PUB/'comparison.mp4',parts())
