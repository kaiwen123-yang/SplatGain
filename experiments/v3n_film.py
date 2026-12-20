"""One attributed film comparing matched pair policies and the coupled extension."""
import os,sys,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
import cv2
from experiments.v3l_film import (MINT,WHITE,GOLD,TEXT,BG,STEEL,label,chapter,read,TITLES,SCENES,
                                    role,pairs,read_frames,unpack,decode,foldqueries)
from experiments.v3m_film import shade

ROOT=Path(__file__).resolve().parents[1]/'results/v3n'
COR=Path(os.environ['COR'])
DATA=Path(os.environ['DATA'])
W,H=1600,944
RATE=12
ARMS=[('dual','v3m  原版'),('joint','v3n  联合编辑'),('fusion','v3n  联合复核'),
      ('go','GOFusion'),('analytic','直接联合优化'),('mlp','等参数 MLP'),('fusionmlp','联合复核 MLP')]


def new(title,note,idx,total):
    img=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(img)
    label(d,(27,44),title,34,WHITE,True)
    label(d,(30,85),note,20,TEXT)
    label(d,(1569,47),f'{idx:03d}  /  {total:03d}',23,MINT,True,'rm')
    d.rectangle((1264,80,1570,86),fill='#28465A')
    d.rectangle((1264,80,1264+int(306*idx/total),86),fill=MINT)
    return img,d


def tile(img,d,j,rgb,name,val='',highlight=False,nearest=False):
    x=24+(j%4)*391
    y=113+(j//4)*341
    d.rectangle((x,y,x+379,y+327),fill='#172C43')
    label(d,(x+10,y+21),name,21,MINT if highlight else WHITE,True)
    label(d,(x+368,y+21),val,20,GOLD,True,'rm')
    if rgb is None:
        label(d,(x+190,y+183),'缺参考位姿',23,STEEL,False,'mm')
    else:
        thumb=cv2.resize(rgb,(380,285),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        img.paste(Image.fromarray(thumb),(x,y+43))


def counts(d,data,note):
    for j,key in enumerate(('joint','fusion')):
        x=25+786*j
        label(d,(x,832),'联合编辑' if j==0 else '联合复核',21,MINT,True)
        if key in data:
            a,b=data[key]
            label(d,(x+125,832),f'纠错  {a:,}',21,MINT,True)
            label(d,(x+340,832),f'误改  {b:,}',21,GOLD,True)
            label(d,(x+555,832),f'净增  {a-b:+,}',21,WHITE,True)
        else:label(d,(x+125,832),'该查询无有效评分',19,TEXT)
    d.line((25,870,1573,870),fill='#34506C',width=1)
    label(d,(25,904),note,19,TEXT)
    label(d,(1570,904),'SplatGain    /    v3n',20,STEEL,True,'rm')


def metric(r):return f"{100*int(r['ok10'])/int(r['valid']):.2f}%"


def tum(j):
    scene=SCENES[j]
    p=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    paths={a:DATA/'scores'/scene/(a+('_0' if a in ('analytic','go') else '_11')) for a,_ in ARMS}
    tables={a:{int(r['index']):r for r in read(d/'per_view.csv')} for a,d in paths.items()}
    if any(set(r)!=set(tables['joint']) for r in tables.values()):raise ValueError('different images')
    records=[(i,r) for i,(_,_,r) in enumerate(pairs(p)[0]) if role(i,40)=='query']
    for k,(i,r) in enumerate(records,1):
        fr=next(read_frames([r],p))
        gt=fr.depth.astype('d')
        valid=(gt>=.30)&(gt<=8.)
        group='开发检验' if j<4 else '训练内回放'
        img,d=new(group+'    /    '+TITLES[j],f'第 {i} 帧      ·      右上为 10 cm 内正确率      ·      下方像素变化相对原版 v3m      ·      固定种子 11',k,len(records))
        tile(img,d,0,np.rint(fr.rgb*255.).astype('u1'),'TUM RGB-D','留出实拍')
        good={}
        for index,(arm,title) in enumerate(ARMS,1):
            row=tables[arm].get(i)
            if row is None:
                tile(img,d,index,None,title)
                continue
            with np.load(paths[arm]/f'{i}.npz') as z:
                tile(img,d,index,z['rgb'],title,metric(row),arm in ('joint','fusion'))
                good[arm]=valid&(z['z']>0)&(abs(z['z']-gt)<=.1)
                if int(good[arm].sum())!=int(row['ok10']):raise ValueError('pixel mismatch')
        gap={key:(int((good[key]&~good['dual']).sum()),int((~good[key]&good['dual']).sum()))
             for key in ('joint','fusion')} if good else {}
        counts(d,gap,'TUM RGB-D   /   Sturm et al.   /   CC BY 3.0      ·      共同初始轨迹，联合复核组会在写图时局部修正相机。')
        yield img


def corridor(n):
    order=foldqueries(n)
    base=COR/f'maps/{n}/vis'
    rows={a:read(base/a/'scores.csv') for a,_ in ARMS}
    heat={}
    for key,_ in ARMS:
        if key in ('go','dual'):continue
        with np.load(base/key/'grid.npz') as q:
            assert np.array_equal(q['ids'],order)
            heat[key]=q['cells'].astype('i4')
    for j,i in enumerate(order):
        ref=unpack(COR/f'indoor_check_1219/reference/{i}.depth',(480,640),'<u2')
        valid=(ref>=300)&(ref<=8000)
        def grid(x):return x.reshape(15,32,20,32).sum((1,3)).astype('i4')
        total=grid(valid)
        img,d=new(f'整圈留出    /    第 {n} 圈',f'第 {i} 帧      ·      每格 32 × 32 像素      ·      青色正确率高，红色低，深蓝为参考不足',j+1,len(order))
        ok={}
        for idx,(a,name) in enumerate(ARMS,1):
            r=rows[a][j]
            if a in heat:
                assert np.array_equal(heat[a][j,0],total)
                part=heat[a][j,1]
            else:
                depth=decode(base/a,i)[1]
                part=grid(valid&(depth>0)&(np.abs(depth-ref*.001)<=.1))
            if part.sum()!=int(r['ok10']) or int(r['index'])!=i:raise ValueError('sequence mismatch')
            ok[a]=part
            tile(img,d,idx,shade(total,part),name,metric(r),a in ('joint','fusion'),True)
        tile(img,d,0,shade(total,ok['joint']-ok['dual'],True),'联合编辑减 v3m','±2 个百分点',False,True)
        delta={a:(int(rows[a][j]['recovered']),int(rows[a][j]['damaged'])) for a in ('joint','fusion')}
        assert all(g-b==(ok[a]-ok['dual']).sum() for a,(g,b) in delta.items())
        counts(d,delta,'左上为正确率差值，青色改善，橙色退化。两组的纠错与误改均相对原版 v3m。公开画面仅含区域统计。')
        yield img


def cards():
    yield chapter('SPLATGAIN    /    v3n     01','一对高斯，应该怎样一起改？','比较相同实际写入预算下的联合决策、延迟撤销与位姿修正。',
        [('联合编辑','每对包含两个不同 UID 和可核查的来源。约束动作一起生效。'),
         ('严格对照','每个成熟窗口先写 32 对，复核撤回 8 对，最终保留 24 对。'),
         ('联合复核','同一网络第二次读取传感器反馈，结合相机与表面修正选保留集。'),
         ('系统参考','原版 v3m 和 GOFusion 按已封存地图复算，保留各自的更新流程。')])
    yield chapter('SPLATGAIN    /    v3n     02','从末图看改对和改错','三折走廊在原有相机与查询上计分。每次只用另两圈建图。',
        [('统计单位','青色表示 10 cm 内正确率高，红色表示漏面或深度偏差更大。'),
         ('左上角','联合编辑相对原版 v3m 的正确率变化，色阶截断于 ±2 个百分点。'),
         ('下方两组','同一像素由错变对计作纠错，由对变错计作误改。'),
         ('限制','局部复核只用保留圈的见证。三折不属于独立的三处场景。')])
    yield chapter('SPLATGAIN    /    v3n     03','联合作用确实存在，模型优势仍须核验','对照每种方法的实际写入与撤回。完整均值、逐序列指标与消融见同目录总表。',
        [('反事实','6,834 次传感器观测中，209 次联合收益与两项单独收益之和反向。'),
         ('公平比较','直接法、MLP、Transformer 采用同一候选生成方法和成对写入预算。'),
         ('阅读提示','同预算优势与超过上一版是两个问题，仍须同时检查漏面与画质。'),
         ('数据署名','TUM RGB-D    /    J. Sturm et al.    /    IROS 2012    /    CC BY 3.0') ])


def story():
    intro,mid,end=cards()
    yield intro,6*RATE
    for j in range(7):
        for frame in tum(j):yield frame,3
    yield mid,6*RATE
    for n in [1,2,3]:
        for frame in corridor(n):yield frame,1
    yield end,7*RATE


def encode():
    final=ROOT/'comparison.mp4'
    temp=final.with_suffix('.pending.mp4')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s',f'{W}x{H}','-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
              '-preset','medium','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',temp],
              stdin=subprocess.PIPE) as encoder:
        n=0
        for frame,reps in story():
            if frame.size!=(W,H):
                padded=Image.new('RGB',(W,H),BG)
                padded.paste(frame.resize((1416,944)),(92,0))
                frame=padded
            encoder.stdin.write(frame.tobytes()*reps)
            n+=reps
        encoder.stdin.close()
        if encoder.wait():raise ValueError('ffmpeg')
    if n!=2301:raise ValueError('missing frames')
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',temp,'-f','null','-'],check=True)
    temp.replace(final)
    print(n,final.stat().st_size,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if '--preview' in sys.argv:
        for t,im in [('office',next(tum(0))),('lap',next(corridor(1)))]:
            im.resize((1040,614)).save(COR/(t+'.jpg'),quality=91)
    else:encode()
