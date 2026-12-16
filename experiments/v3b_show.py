"""One local narrated film and one matching table built from the sealed v3b ledgers.

Prepare optional sensor inputs with v3b_show_sources.py, v3b_views.py and
v3b_pixel_pairs.py. Local voice files come from v3b_show_voice.ps1 -Rate 3.
Only the numeric table can be regenerated from the repository alone.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv
from functools import lru_cache
from statistics import median
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from experiments.v3_video_compare import ffmpeg,verify

W,H,FPS=1920,1080,24
INK='#0A1924'
CARD='#122938'
LINE='#2C4856'
AQUA='#5AE5C1'
CORAL='#FFA478'
LIGHT='#F2F8FC'
SUB='#B2C9D5'
BLUE='#69AAFF'
SLATE='#789BAF'
GOLD='#FFDC82'
ROOT=Path('results/v3b')


def read(path,**where):
    with (ROOT/path).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]


def one(path,**where):
    r,=read(path,**where)
    return r


def evidence():
    tr='track/first/issued.csv'
    old,new=[one(tr,arm=k,scene='1_desk2',support='available') for k in ('C7','full')]
    room=[one(tr,arm=k,scene='1_room',support='common') for k in ('C7','full')]
    glob=[one('map/live/summary.csv',case='desk2_R5',clock='end',renderer='bounded',arm=k)
          for k in ['base','direct','review']]
    scores=[sorted(read('map/live/scores.csv',case='desk2_R5',clock='end',renderer='bounded',arm=k),
                   key=lambda r:int(r['index'])) for k in ['base','direct','review']]
    for total,part in zip(glob,scores,strict=True):
        assert len(part)==15 and [int(r['index']) for r in part]==list(range(39,600,40))
        assert abs(float(total['far_pct'])-100*sum(int(r['far']) for r in part)/sum(int(r['valid']) for r in part))<1e-8
    avg={r['method']:r for r in read('system/factorial/means.csv',scene='macro',clock='final',projection='bounded')}
    avg['seed']=one('system/macro.csv',arm='seed',clock='final',projection='bounded')
    trials=read('system/factorial/runs.csv')
    speed=read('system/graph_check.csv')
    dispatch=read('system/graph/runs.csv')
    assert (int(old['accepted']),int(new['accepted']),int(old['attempted']),int(new['attempted']))==(451,605,605,605)
    assert [int(r['matched']) for r in room]==[1319,1319]
    assert len(trials)==36 and sum(int(r['feedback_after_edit']) for r in trials)==3690
    assert len(speed)==71 and all(r['equal']=='1' and float(r['error'])==0 for r in speed)
    assert len(dispatch)==4 and all(int(r['scheduled'])==72 for r in dispatch)
    assert int(avg['geo']['wins_vs_plain_hit_l1_cm'])==9
    delivery=[sum(int(r['timely_updated']) for r in dispatch if r['arm'].startswith(k)) for k in ('eager','graph')]
    times=[median(float(r[k]) for r in speed) for k in ['eager_ms','graph_ms']]
    stats={m:[float(avg[m][k]) for k in ('hit_l1_cm','ok2_pct','miss_pct')] for m in avg}
    return dict(room=[100*float(r['ate_rmse_m']) for r in room],scores=scores,
                far=[float(r['far_pct']) for r in glob],fine=[float(r['ok2_pct']) for r in glob],
                speed=times,delivery=delivery,stats=stats,trial=trials)


def rows(d):
    c,n=d['room']
    base,wrong,safe=d['far']
    _,old,new=d['fine']
    e,g=d['speed']
    u,v=d['delivery']
    a,b=d['stats']['plain'],d['stats']['geo']
    return [
        ('找回跟踪','desk2 · 有位置输出的时刻','上一版 → 新前端','451 / 605','605 / 605','多 154 次'),
        ('减小漂移','room · 轨迹误差 ATE ↓','上一版 → 新前端',f'{c:.2f} cm',f'{n:.2f} cm',f'降低 {100*(1-n/c):.1f}%'),
        ('拦住错层','desk2 · 过远率 ↓','直接更新 → 历史复核',f'{wrong:.2f}%',f'{safe:.2f}%',f'降 {wrong-safe:.2f} 个百分点'),
        ('恢复细节','desk2 · 2 cm 正确率 ↑','直接更新 → 历史复核',f'{old:.2f}%',f'{new:.2f}%',f'升 {new-old:.2f} 个百分点'),
        ('改善深度','四段 · 命中深度误差 ↓','普通 → 几何 Transformer',f'{a[0]:.3f} cm',f'{b[0]:.3f} cm',f'少 {10*(a[0]-b[0]):.2f} 毫米'),
        ('提高精度','四段 · 2 cm 正确率 ↑','普通 → 几何 Transformer',f'{a[1]:.2f}%',f'{b[1]:.2f}%',f'升 {b[1]-a[1]:.2f} 个百分点'),
        ('加快推理','desk · 单次决策中位数 ↓','常规推理 → CUDA Graph',f'{e:.2f} ms',f'{g:.2f} ms',f'提速 {e/g:.2f} 倍'),
        ('按时交付','desk · 250 ms 内精修图 ↑','常规推理 → CUDA Graph',f'{u} / 144',f'{v} / 144',f'多 {v-u} 张')]


@lru_cache(None)
def font(n,bold=False,latin=False):
    return ImageFont.truetype(str((FONTS[3 if bold else 2] if latin else FONTS[1 if bold else 0])),n)


def put(draw,x,y,text,size=32,color=LIGHT,bold=False,anchor='lm',latin=False,limit=None):
    f=font(size,bold,latin)
    if limit and f.getlength(text)>limit:
        raise ValueError((text,f.getlength(text),limit))
    draw.text((x,y),text,fill=color,font=f,anchor=anchor)


def card(p,x,y,w,h,fill=CARD,r=20):
    p.rounded_rectangle((x,y,x+w,y+h),r,fill=fill)


def table(d):
    im=Image.new('RGB',(W,H),INK)
    p=ImageDraw.Draw(im)
    put(p,62,55,'SplatGain',39,AQUA,True,latin=True)
    put(p,295,55,'v3   /   第二阶段实测',29,SUB,True)
    put(p,1856,55,'TUM RGB-D     ·     D54 工作站     /     2026.12.16',27,SUB,anchor='rm')
    put(p,62,134,'从跟踪恢复到地图交付，八项实测变化',54,LIGHT,True)
    cols=[78,334,760,1302,1558,1853]
    card(p,49,198,1822,64,'#203D4B',10)
    for j,k in enumerate(['成果','场景与指标','对照方法 → 改进方法','对照值','改进值','变化']):
        put(p,cols[j],230,k,27,SUB,True,'rm' if j>2 else 'lm')
    for i,row in enumerate(rows(d)):
        y=305+i*78
        if i%2==0:
            p.rectangle((49,y-37,1871,y+37),fill='#102430')
        if i%2==0 and i:
            p.line((49,y-39,1871,y-39),fill=LINE,width=2)
        for j,val in enumerate(row):
            put(p,cols[j],y,val,[33,30,28,33,33,30][j],AQUA if j in (4,5) else LIGHT if j in (0,3) else SUB,
                j in (0,3,4,5),'rm' if j>2 else 'lm',j in (3,4),[243,409,383,213,232,283][j])
    p.line((49,896,1871,896),fill=LINE,width=2)
    for j,(tag,desc) in enumerate([
        ('地图复核','固定恢复轨迹，15 个留出视角。过远指比实测远超 10 cm。原融合过远率为 11.83%，复核后恢复到相近水平。'),
        ('模型对照','四段等权、三种子、限幅末图。对比无网络融合，几何模型的 2 cm 正确率提高 0.78 个百分点，平均误差增加 1.40 毫米。'),
        ('交付限制','71 组相同输入的写回结果完全一致。按时精修统计来自两轮交叉实测。工作站共享负载，尚无 Jetson Orin NX 实测。')]):
        put(p,69,934+49*j,tag,24,GOLD,True)
        put(p,222,934+49*j,desc,24,SUB,limit=1625)
    return im


def fonts(folder):
    global FONTS
    FONTS=[folder/x for x in ('msyh.ttc','msyhbd.ttc','arial.ttf','arialbd.ttf')]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    fonts(a.fonts)
    a.out.mkdir(exist_ok=True,parents=True)
    table(evidence()).save(a.out/'SplatGain-v3-results.png')
