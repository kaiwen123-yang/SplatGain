"""Single public comparison. Validate every TUM mask; private corridor data remain coarse counts."""
import cv2,numpy as np,torch,os,sys,subprocess
from pathlib import Path
from PIL import ImageDraw
from experiments.v3l_film import (MINT,WHITE,GOLD,TEXT,BG,STEEL,label,read,TITLES,SCENES,
    role,pairs,read_frames,foldqueries)
from experiments.v3m_film import shade
from experiments.v3q_film import new,tile,frame_card,metric,W,H,RATE
from experiments.v3l_score import render,field,query_list
from experiments.v3u_forks import PUB,DATA,publish
from experiments.v3u_report import locate
BASE=DATA.parent
COR=Path(os.environ['COR'])
VS=Path(os.environ['VS'])
VT=Path(os.environ['VT'])
TUM=[('snet','v3s'),('tnet','v3t'),('joint','v3u  连续决策'),
     ('ddd','直接几何'),('pool','同参 MLP'),('go','GOFusion')]
HELD=[('snet','v3s'),('tnet','v3t'),('joint','v3u  连续决策'),('ddd','直接几何'),
      ('pool','同参 MLP'),('go','GOFusion'),('limit_joint','限点  v3u'),('limit_ddd','限点  直接几何')]

def footer(d,left,right,note):
    for k,t in enumerate([left,right]):label(d,(28+782*k,829),t,22,MINT if not k else GOLD,True)
    d.line((25,867,1573,867),fill='#34506C',width=1)
    label(d,(25,904),note,19,TEXT)
    label(d,(1570,904),'SplatGain    /    v3u',20,STEEL,True,'rm')

def card(*args):
    img=frame_card(*args)
    d=ImageDraw.Draw(img)
    d.rectangle((0,835,W,H),fill=BG)
    label(d,(67,875),'SplatGain    /    v3u         RGB-D    ·    3D Gaussian Splatting',22,STEEL)
    return img

def prepared(scene,arm):
    k=0 if arm in ('fusion','ddd','go') else 11
    work,name=locate(arm,k)
    key=f'{scene}/{name}_{k}'
    d=work/'scores'/key
    table=read(d/'per_view.csv')
    model=None
    if arm not in ('ddd','go','fusion'):
        model,sha,_,_=field(work/'maps'/key,False)
        assert read(d/'summary.csv')[0]['map_sha']==sha
    raw=np.fromfile(d/'correct.bin','u1')
    ix=0
    rows={}
    for r in table:
        idx=int(r['index'])
        end=ix+(int(r['valid'])+7)//8
        rows[idx]=(r,raw[ix:end])
        ix=end
    assert ix==len(raw)
    return d,model,rows

def tum(j,save):
    scene=SCENES[j]
    p=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    sensors={i:r for i,(_,_,r) in enumerate(pairs(p)[0]) if role(i,40)=='query'}
    items={a:prepared(scene,a) for a,_ in TUM+[('fusion','')]}
    assert all(list(t[2])==list(items['ddd'][2]) for t in items.values())
    queries=dict(query_list(scene))
    assert list(queries)==list(sensors)
    for k,(i,r) in enumerate(sensors.items(),1):
        fr=next(read_frames([r],p))
        img,d=new(('开发回归' if j<4 else '训练来源回放')+'    /    '+TITLES[j],
            f'第 {i} 帧     ·     右上为 10 cm 深度正确率     ·     种子 11     ·     右下比较 v3u 与 v3t',k,len(sensors))
        tile(img,d,0,np.rint(fr.rgb*255).astype('u1'),'TUM RGB-D','留出实拍')
        masks={}
        gt=fr.depth.astype('d')
        valid=(gt>=.3)&(gt<=8.)
        for t,(a,title) in enumerate(TUM,1):
            folder,model,rows=items[a]
            if i not in rows:
                assert queries[i].pose is None
                tile(img,d,t,None,title)
                continue
            row,bits=rows[i]
            if model is not None:rgb,z=render(model,queries[i])
            else:
                with np.load(folder/f'{i}.npz') as f:rgb,z=f['rgb'],f['z']
            ok=valid&(z>0)&(abs(z-gt)<=.1)
            assert int(ok.sum())==int(row['ok10']) and int(valid.sum())==int(row['valid'])
            assert np.array_equal(np.packbits(ok[valid]),bits)
            tile(img,d,t,rgb,title,metric(row),a=='joint')
            masks[a]=ok
        if not masks:
            tile(img,d,7,None,'对比变化')
            footer(d,'无参考位姿，保留原时刻','不计入任何方法的有效分母','TUM RGB-D   /   J. Sturm et al.   /   CC BY 3.0')
            yield img
            continue
        edge=np.zeros_like(valid)
        for a,b in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
            jump=valid[a]&valid[b]&(np.abs(gt[a]-gt[b])>.10)
            edge[a]|=jump
            edge[b]|=jump
        base=np.zeros_like(valid)
        base[valid]=np.unpackbits(items['fusion'][2][i][1],count=int(valid.sum())).astype(bool)
        fixed=masks['joint']&~masks['tnet']
        harmed=~masks['joint']&masks['tnet']
        lost=~base&masks['snet']&~masks['tnet']
        back=lost&masks['joint']
        rgb=np.full((480,640,3),[13,27,43],dtype='u1')
        rgb[valid]=[43,60,80]
        rgb[edge]=[73,92,112]
        rgb[fixed]=[70,200,250]
        rgb[harmed]=[255,127,66]
        rgb[back]=[176,250,105]
        delta=int(fixed.sum())-int(harmed.sum())
        tile(img,d,7,rgb,'v3u 对 v3t',f'{delta:+,} 像素',True,True)
        edge_net=int((fixed&edge).sum())-int((harmed&edge).sum())
        footer(d,f'纠正 {fixed.sum():,}     误改 {harmed.sum():,}     找回旧修复 {back.sum():,} / {lost.sum():,}',
            f'边缘净变化 {edge_net:+,}       非边缘净变化 {delta-edge_net:+,}',
            '浅绿为找回旧修复，蓝为其余纠正，橙为误改。     TUM RGB-D    /    J. Sturm et al.    /    CC BY 3.0')
        meta=dict(scene=scene,index=i,valid=int(valid.sum()),edge=int(edge.sum()),fixed=int(fixed.sum()),harmed=int(harmed.sum()),
                  edge_net=edge_net,interior_net=delta-edge_net,net=delta,previous=int(lost.sum()),restored=int(back.sum()))
        save(img,meta)
        yield img

def corridor(n):
    order=foldqueries(n)
    groups=[]
    for a,title in HELD:
        d=(VS/f'boards/{n}/relation/scores' if a=='snet' else VT/f'boards/{n}/selective/scores' if a=='tnet'
           else BASE/f'boards/{n}/{a}/scores' if a.removeprefix('limit_') in ('joint','pool')
           else COR/f'score/{n}/P1/{a}/X1')
        with np.load(d/'grid.npz') as z:
            assert np.array_equal(z['ids'],order)
            groups.append((title,read(d/'scores.csv'),z['cells'].astype('i8')))
    for j,i in enumerate(order):
        img,d=new(f'整圈留出    /    第 {n} 圈',f'第 {i} 帧     ·     统一轨迹与读出相机     ·     各区域 10 cm 正确率，青色高，红色低',j+1,len(order))
        count=groups[0][2][j,0]
        vals=[]
        for slot,(title,rows,cells) in enumerate(groups):
            row=rows[j]
            assert (cells[j,0]==count).all() and int(row['valid'])==count.sum()
            ok=cells[j,1]
            assert ok.sum()==int(row['ok10']) and int(row['index'])==i
            tile(img,d,slot,shade(count,ok),title,metric(row),slot in (2,6),True)
            vals.append(int(ok.sum()))
        delta=lambda a,b:f'{100*(vals[a]-vals[b])/count.sum():+.5f} 个百分点'
        footer(d,'完整场    v3u 相对直接法     '+delta(2,3),'限点场    v3u 相对直接法     '+delta(6,7),
            '每格汇总 32 × 32 像素。限点场含颜色层不超过 125 万点，点数不能代表功耗。')
        yield img

def story():
    yield card('SPLATGAIN   /   v3u      01','丢失的修复找回来了吗？',
        '七段真实 RGB-D。上排为实拍和三代模型，下排为直接法、MLP、GOFusion 与逐像素变化。',
        [('旧修复','普通融合做错、v3s 修好、v3t 又做错的像素。找回后标浅绿。'),
         ('局部组合','位置、动作、结构独立开关。重算相机和表面后，再按观测选择性撤销。'),
         ('比较约束','自研组每个完整窗口暂写 64 行、保留 48 行。外部系统按原生方式更新。'),
         ('评价范围','四段开发与三段训练来源分开。所有方法使用相同查询和有效参考深度。')]),7*RATE
    records=[]
    replay={}
    historical={}
    prior={('1_desk2',279):'桌面边界与远处稳定面',('2_desk',1439):'训练来源的整体失准'}
    factors={'找回旧修复最多':'restored','全图净增最多':'net','全图净增最少':'net'}
    def save(img,meta):
        records.append(meta)
        key=(meta['scene'],meta['index'])
        if key in prior:historical[prior[key]]=(img.copy(),meta)
        if meta['scene'] not in SCENES[:4]:return
        for kind,key in factors.items():
            direction=-1 if kind.endswith('最少') else 1
            if kind not in replay or meta[key]*direction>replay[kind][1][key]*direction:
                replay[kind]=(img.copy(),meta)
    for j in range(7):
        for img in tum(j,save):yield img,3
    assert len(records)==287
    publish(PUB,'film_frames',records)
    selected=[]
    assert len(historical)==2
    for z,(kind,(img,r)) in enumerate([*historical.items(),*replay.items()],1):
        d=ImageDraw.Draw(img)
        d.rectangle((0,0,W,104),fill=BG)
        old=kind in historical
        label(d,(27,44),('上轮案例复查' if old else '开发帧复查')+'    /    '+kind,34,WHITE,True)
        note='v3t 报告中的同帧回放，种子 11，右下为相对 v3t 的逐像素变化' if old else '按种子 11 的实际像素数回看极值，不能代替场景均值'
        label(d,(28,85),f"{TITLES[SCENES.index(r['scene'])]}    第 {r['index']} 帧      ·      {note}",21,TEXT)
        label(d,(1569,47),f'{z:02d}   /   05',23,MINT,True,'rm')
        selected.append(dict(rank=z,example=('historical' if old else 'extreme'),**r))
        yield img,5*RATE
    publish(PUB,'film_focus',selected)
    yield card('SPLATGAIN   /   v3u      02','用另外两圈建图，读出目标整圈',
       '同一处走廊三次留出。统一估计相机和读出视角，保留全部六次未定位时刻。',
       [('上排','v3s、v3t、v3u 与直接几何法的完整场。'),
        ('下排','同参 MLP、GOFusion，以及限点的 v3u 与直接法。'),
        ('颜色','区域正确率从红到青递增，深蓝表示参考不足。原始走廊画面不公开。'),
        ('适用范围','画面是区域统计。同一相机下只比较地图，未评价自主跟踪和实时性。')]),7*RATE
    for n in (1,2,3):
        for img in corridor(n):yield img,1
    m={v['arm']:v for v in read(PUB/'macro.csv') if v['split']=='dev'}
    v,=read(PUB/'verdict.csv')
    acc=lambda a:f"{float(m[a]['ok10_pct']):.5f}%"
    gain=float(v['edge_vs_s']);harm=float(v['interior_harm_vs_s']);fix=float(v['corrections_vs_t'])
    result='全部通过' if int(v['all_criteria']) else '未全部通过'
    yield card('SPLATGAIN   /   v3u      03','连续末图的预设判据'+result,
       '四段 fr1 等权，学习组先平均三个种子。纠正与误改共用普通融合参照。差值单位为百分点。',
       [('全图正确率','v3u   '+acc('joint')+'       直接法   '+acc('ddd')+'       MLP   '+acc('pool')),
        ('参考组','v3s   '+acc('snet')+'       v3t   '+acc('tnet')+'       GOFusion   '+acc('go')),
        ('区域变化',f'相对 v3s，边缘正确率 {gain:+.5f}，非边缘误改率 {harm:+.5f}。'),
        ('找回修复',f'相对 v3t 的全图纠正率变化 {fix:+.5f}。     TUM RGB-D   /   J. Sturm et al.   /   CC BY 3.0')]),8*RATE


@torch.inference_mode()
def encode():
    tmp=PUB/'preview.pending.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
        '-preset','medium','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',tmp],stdin=subprocess.PIPE) as enc:
        total=0
        for img,n in story():
            assert img.size==(W,H)
            enc.stdin.write(img.tobytes()*n)
            total+=n
            if total%160==0:print(total,flush=True)
        enc.stdin.close()
        assert enc.wait()==0
    assert total==2637 and tmp.stat().st_size<100*1024**2
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',tmp,'-f','null','-'],check=True)
    tmp.replace(PUB/'comparison.mp4')
    print('checked',total,flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if '--preview' in sys.argv:
        with torch.inference_mode():
            for j in range(7):next(tum(j,lambda img,meta:None)).save(BASE/f'tmp/head_{j}.png')
            next(corridor(1)).save(BASE/'tmp/board.png')
    else:encode()
