"""Single public comparison with signed transitions and no private imagery or poses."""
import os,sys
from pathlib import Path
import numpy as np
import cv2
from experiments.v3l_film import (chapter,label,board,card,cell,val,encode,read,unpack,decode,TITLES,
                                  RATE,SCENES,pairs,role,read_frames,foldqueries,TEXT,MINT,WHITE,GOLD)

PUB=Path(__file__).resolve().parents[1]/'results/v3m'
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
ARMS=[('dual','v3m  Transformer'),('trace','v3l  原始版本'),('direct','直接规则'),('mlp','等参数 MLP'),('go','GOFusion')]


def tum(j):
    name=SCENES[j]
    root=DATA/'data'/('rgbd_dataset_freiburg'+name)
    raw=[(i,frame) for i,(_,_,frame) in enumerate(pairs(root)[0]) if role(i,40)=='query']
    paths={k:DATA/'scores'/name/(k+('_0' if k in ('direct','go') else '_11')) for k,_ in ARMS}
    scores={k:{int(v['index']):v for v in read(p/'per_view.csv')} for k,p in paths.items()}
    if any(set(s)!=set(scores['dual']) for s in scores.values()):raise ValueError('view mismatch')
    def resize(rgb):return cv2.resize(rgb,(452,339),interpolation=cv2.INTER_AREA)
    for pos,(i,t) in enumerate(raw,1):
        frame=next(read_frames([t],root))
        title=('开发集' if j<4 else '训练内回放')+'     /     '+TITLES[j]
        im,d=board(title,f'第 {i} 帧     ·     同相机末图渲染     ·     种子 11     ·     右上为有效像素的 10 cm 正确率',pos,len(raw))
        card(im,d,0,'TUM RGB-D',resize(np.rint(frame.rgb*255).astype('u1')),'留出实拍')
        gt=frame.depth.astype('d')
        ok=(gt>=.3)&(gt<=8.)
        good={}
        for q,(k,tag) in enumerate(ARMS,1):
            row=scores[k].get(i)
            if row is None:
                card(im,d,q,tag,None)
                continue
            with np.load(paths[k]/f'{i}.npz') as a:
                card(im,d,q,tag,resize(a['rgb']),val(row),k=='dual')
                v=a['z']
                good[k]=ok&(v>0)&(abs(v-gt)<=.1)
                if good[k].sum()!=int(row['ok10']):raise ValueError('inconsistent depth')
        if good:
            gain=int((good['dual']&~good['trace']).sum())
            loss=int((~good['dual']&good['trace']).sum())
            label(d,(25,924),'v3m 相对 v3l',20,TEXT)
            label(d,(203,924),f'纠错  {gain:,}',21,MINT,True)
            label(d,(419,924),f'误改  {loss:,}',21,GOLD,True)
            label(d,(633,924),f'净增  {gain-loss:+,}  像素',20,WHITE)
        else:label(d,(25,924),'参考位姿缺失，保留查询位置，不参与量化。',21,TEXT)
        label(d,(1416,924),'TUM RGB-D   /   Sturm et al.   /   CC BY 3.0',17,TEXT,False,'rm')
        yield im


def shade(count,success,diff=False):
    if diff:
        scale=(success/np.maximum(1,count)/.02).clip(-1,1)
        low,neutral,high=np.array([242,121,74]),np.array([220,228,235]),np.array([17,158,141])
    else:
        scale=2.*success/np.maximum(1,count)-1.
        low,neutral,high=np.array([172,68,57]),np.array([254,202,120]),np.array([49,204,183])
    image=neutral+(low-neutral)*np.maximum(0.,-scale)[:,:,None]+(high-neutral)*np.maximum(0.,scale)[:,:,None]
    image[count<32]=[44,63,83]
    return cv2.resize(image.astype('u1'),(452,339),interpolation=cv2.INTER_NEAREST)


def lap(n):
    frames=foldqueries(n)
    base=COR/f'maps/{n}/vis'
    rows={k:read(base/k/'scores.csv') for k,_ in ARMS}
    grids={}
    for k in ('dual','mlp','direct'):
        with np.load(base/k/'grid.npz') as f:
            if not np.array_equal(f['ids'],frames):raise ValueError('grid order')
            grids[k]=f['cells'].astype('i4')
    for j,i in enumerate(frames):
        ref=unpack(COR/f'indoor_check_1219/reference/{i}.depth',(480,640),'<u2')
        valid=(ref>=300)&(ref<=8000)
        def block(y):return y.reshape(15,32,20,32).sum((1,3)).astype('i4')
        count=block(valid)
        counts={}
        im,d=board(f'整圈留出     /     第 {n} 圈',f'第 {i} 帧     ·     每格 32 × 32 像素    ·    青色正确率高，红色低，深蓝为有效参考不足',j+1,len(frames))
        for q,(k,tag) in enumerate(ARMS):
            r=rows[k][j]
            if int(r['index'])!=i:raise ValueError('clock')
            if k in grids:
                grid=grids[k][j]
                if not np.array_equal(count,grid[0]):raise ValueError('support')
                values=grid[1]
            else:
                z=decode(base/k,i)[1]
                values=block(valid&(z>0)&(np.abs(z-ref*.001)<=.1))
            if values.sum()!=int(r['ok10']):raise ValueError('score mismatch')
            counts[k]=values
            card(im,d,q,tag,shade(count,values),val(r),k=='dual')
        v=rows['dual'][j]
        plus,minus=int(v['recovered']),int(v['damaged'])
        diff=counts['dual']-counts['trace']
        if diff.sum()!=plus-minus:raise ValueError('unpaired transitions')
        card(im,d,5,'正确率变化  /  v3m 减 v3l',shade(count,diff,True),'±2 个百分点',True)
        label(d,(25,924),f'纠错  {plus:,}',21,MINT,True)
        label(d,(245,924),f'误改  {minus:,}',21,GOLD,True)
        label(d,(475,924),f'净增  {plus-minus:+,}  像素',21)
        label(d,(1416,924),'右下差值图    /    青色改善，橙色退化，浅灰接近不变',20,TEXT,False,'rm')
        yield im


def story():
    yield chapter('SPLATGAIN   /   v3m     01','一笔修改，救回了多少像素？','七条 TUM 真实序列，三折整圈留出。先看末图，再分开看纠错和误改。',
        [('纠错','v3l 漏面或偏差超过 10 cm，v3m 落入 10 cm 内。'),
         ('误改','原本正确的表面被改错或丢失。两种变化使用相同的参考像素。'),
         ('同预算对照','v3m、直接规则、MLP 共享候选生成、编辑上限和复核方式。'),
         ('系统对照','原版 v3l 与 GOFusion 使用相同输入和相机，各自的更新方式保留。')]),6*RATE
    for j in range(7):
        for im in tum(j):yield im,3
    yield chapter('SPLATGAIN   /   v3m     02','走廊重访，改动落在哪里？','轮流整圈留出。画面只显示正确率分布和变化量，保留全部失败帧。',
        [('选点','按空间体素和表面方向分配，优先处理可见的跨圈几何冲突。'),
         ('复核','用另一幅保留圈的观测复核，发现损害时恢复源贡献。'),
         ('右下角','青色表示局部改善，橙色表示退化。用 ±2 个百分点显示小差异。'),
         ('证据边界','三次行走共享同一走廊。使用估计相机，不能由图像反推定位精度。')]),6*RATE
    for n in [1,2,3]:
        for im in lap(n):yield im,1
    yield chapter('SPLATGAIN   /   v3m     03','候选覆盖扩大，净收益仍然很小','三折走廊合并统计。完整数值、七段分项和消融见 comparison.png 及研究记录。',
        [('相对原版 v3l','纠正 316,411 个像素，新增错误 274,495 个，净增 41,916 个。'),
         ('10 cm 正确率','v3m 为 30.007%，直接规则为 30.005%，等参数 MLP 为 30.011%。'),
         ('外部比较','走廊深度正确率高于 GOFusion，覆盖率与感知画质仍有差距。'),
         ('数据署名','TUM RGB-D    /    J. Sturm et al.    /    IROS 2012    /    CC BY 3.0')]),7*RATE


if __name__=='__main__':
    cv2.setNumThreads(1)
    if '--preview' in sys.argv:
        for name,frame in [('tum',next(tum(0))),('lap',next(lap(2)))]:
            frame.resize((864,576)).save(COR/(name+'.jpg'),quality=90)
    else:encode(PUB/'comparison.mp4',story())
