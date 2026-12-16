"""Render the measured SplatGain result film with local Mandarin narration.

Run v3b_show_sources.py for each part on sealed maps. Put the exported files in
base/show/assets, the desk2 masks in base/vis and the xyz views in base/xyz.
Run v3b_show_voice.ps1 -Output <base>/show/voice -Rate 3 before encoding.
"""
from functools import lru_cache
import math
import numpy as np
import cv2
from PIL import Image,ImageDraw
from experiments.v3b_show import (W,H,AQUA,INK,LIGHT,LINE,SUB,SLATE,CORAL,CARD,
                                   card,evidence,put,read,one,table)

TITLE=[
 ('SplatGain   /   v3','真实办公室里的在线三维建图'),
 ('跟踪恢复','相机位置丢失的 154 个时刻，全部找回'),
 ('轨迹漂移','沿着房间走一圈，轨迹误差降低 13.5%'),
 ('地图更新','写进地图之前，先回看过去的观测'),
 ('深度核验','把错误的远表面拦在地图之外'),
 ('闭环更新','改过的高斯，真的参与了下一次定位'),
 ('模型对照','相同输入序列下，几何注意力改善了深度精度'),
 ('与普通融合比较','更多像素落进 2 厘米，平均误差仍有差距'),
 ('计算效率','同一模型，71 次写回结果完全一致'),
 ('实时交付','按时到达的精修图从 3 张增加到 12 张'),
 ('主要结果','第二阶段八项实测变化')]
SRC=['TUM    /    fr1 · desk2','TUM    /    fr1 · desk2','TUM    /    fr1 · room',
     'TUM    /    fr1 · desk2     ·     R5','TUM    /    fr1 · desk2     ·     R5',
     'TUM    /    四条真实序列','限幅末图    /    四段等权','限幅末图    /    三个种子',
     'D54    /    fr1 · desk','D54    /    fr1 · desk','']


def ease(t):
    t=max(0,min(1,t))
    return t*t*(3-2*t)


def fill(p,x,y,width,height,frac,color):
    card(p,x,y,width,height,LINE,height//2)
    length=int(width*min(1,max(frac,0)))
    if length>0:
        card(p,x,y,length,height,color,min(height//2,length//2))


def still(i):
    im=Image.new('RGB',(W,H),INK)
    p=ImageDraw.Draw(im)
    put(p,64,57,'SplatGain   /   v3',34,AQUA,True,latin=True)
    put(p,412,57,f'{i:02d}     {TITLE[i][0]}',28,SUB,True)
    put(p,1850,57,SRC[i],27,SUB,anchor='rm')
    p.line((64,103,1856,103),fill=LINE,width=2)
    put(p,64,170,TITLE[i][1],53,LIGHT,True)
    return im,p


class Clip:
    def __init__(self,path):
        self.c=cv2.VideoCapture(str(path))
        self.n=int(self.c.get(cv2.CAP_PROP_FRAME_COUNT))
        self.i=-1

    def get(self,index):
        if index<self.i:
            self.c.set(cv2.CAP_PROP_POS_FRAMES,index)
            self.i=index-1
        while self.i<index:
            ok,frame=self.c.read()
            if not ok:
                raise RuntimeError('missing video frame')
            self.rgb=frame[:,:,::-1]
            self.i+=1
        return self.rgb


def picture(im,img,x,y,width):
    h=int(width*img.shape[0]/img.shape[1])
    im.paste(Image.fromarray(cv2.resize(img,(width,h),interpolation=cv2.INTER_LINEAR)),(x,y))


def trail(p,xy,n,col,width=5,marker=9):
    points=[tuple(v) for v in xy[:n+1]]
    if len(points)>1:
        p.line(points,fill=col,width=width,joint='curve')
    if marker:
        x,y=points[-1]
        p.ellipse((x-marker,y-marker,x+marker,y+marker),fill=col,outline=INK,width=2)


def screen(xy,x,y,w,h):
    lo=xy.min(0)
    hi=xy.max(0)
    center=(hi+lo)*.5
    return (xy-center)*min(w/(hi[0]-lo[0]),h/(hi[1]-lo[1]))*[1,-1]+[x+w*.5,y+h*.5]


def tiles(im,p,t,arr,y=723):
    for j,(label,value,detail,col) in enumerate(arr):
        x=64+607*j
        card(p,x,y,578,191)
        put(p,x+27,y+37,label,26,SUB)
        put(p,x+26,y+98,value,53,col,True,limit=532)
        put(p,x+27,y+158,detail,25,SUB,limit=533)
        p.rectangle((x+24,y+2,x+24+int(528*ease(4*t-j*.4)),y+5),fill=col)


def under(im,p,text):
    p.line((64,956,1856,956),fill=LINE,width=2)
    put(p,W//2,1008,text,34,LIGHT,True,'mm',limit=1810)


class Film:
    def __init__(self,base):
        self.base=base
        src=base/'show/assets'
        self.out=base/'show'
        self.meta=evidence()
        self.d=dict(np.load(src/'desk2.npz',allow_pickle=False))
        self.r=dict(np.load(src/'room.npz',allow_pickle=False))
        self.mov={s:Clip(src/(s+'.mp4')) for s in ['desk2','room','maps']}
        for name,data in [('desk2',self.d),('room',self.r)]:
            assert len(data['samples'])==self.mov[name].n
        assert self.mov['maps'].n==241
        assert (self.d['ids'][~self.d['previous']]==np.array([int(r['index']) for r in
                read('track/first/failures.csv',scene='1_desk2',arm='C7')])).all()
        for name,expected in zip(('old','new'),self.meta['room'],strict=True):
            val=np.sqrt(np.square(self.r[name]-self.r['reference']).sum(1).mean())*100
            assert abs(val-expected)<1e-7
        cloud=np.load(src/'cloud.npz',allow_pickle=False)
        assert str(cloud['sha'])==one('system/coupled/runs.csv',scene='1_desk2',arm='geo')['sha']
        self.points=cloud['xyz']-np.array([-1.12,.18,1.25],dtype=np.float32)
        self.colors=cloud['color']
        assert len(self.points)==230363
        self.labels=(self.out/'voice/lines.txt').read_text(encoding='utf-8-sig').splitlines()
        assert len(self.labels)==22
        self.q=dict(np.load(base/'vis/0319.npz',allow_pickle=False))
        for k,r in zip(('base','direct','review'),self.meta['scores'],strict=True):
            assert int(r[7]['index'])==319
            for j,key in enumerate(['miss','ok10','near','far'],1):
                assert int(r[7][key])==int((self.q[k+'_mask']==j).sum())
        self.trials=read('system/factorial/factorial.csv',clock='final',projection='bounded')
        self.table=table(self.meta)
        self.clock=read('system/graph/events.csv')
        self.samples=read('system/graph_check.csv')
        self.dots={}
        for group in ['eager','graph']:
            cells=[]
            for k in [1,2]:
                arm=f'{group}_{k}'
                edits={int(v['index']) for v in self.clock if v['arm']==arm and v['kind']=='edit'
                       and v['status']=='accepted' and int(v['applied'])>0}
                ready={int(v['index']) for v in self.clock if v['arm']==arm and v['kind']=='render'
                       and v['status']=='ready' and int(v['edit']) and int(v['index']) in edits
                       and float(v['end'])-float(v['due'])<=250}
                cells.extend(8*i in ready for i in range(72))
            self.dots[group]=cells
        assert [sum(x) for x in self.dots.values()]==self.meta['delivery']
        self.roomplot=screen(np.concatenate([self.r[x][:,:2] for x in ['reference','old','new']]),
                             965,312,812,410).reshape(3,-1,2)
        self.v0=screen(self.d['path'][:,[0,2]],1045,321,740,295)

    def cloud(self,t):
        # A rotating pinhole projection of the actual 3D Gaussian centres.
        az=-.40+.95*ease(t)
        cs,sn=math.cos(az),math.sin(az)
        sy,cy=math.sin(.34),math.cos(.34)
        x,y,z=self.points.T
        a=cs*x+sn*z
        b=-sn*x+cs*z
        depth=cy*b-sy*y+6.4
        f=(1410+140*ease(t))/depth
        u=(a*f+622).astype('i')
        v=((cy*y+sy*b)*f+425).astype('i')
        ok=(u>=0)&(u<1200)&(v>=0)&(v<852)&(depth>0)
        pos=v[ok]*1200+u[ok]
        # A depth test also resolves overlapping screen-space point footprints.
        zbuf=np.full((852,1200),100.,'f')
        np.minimum.at(zbuf.ravel(),pos,depth[ok])
        visible=ok.copy()
        visible[ok]=depth[ok]==zbuf.ravel()[pos]
        idx=np.zeros((852,1200),'i')
        idx[v[visible],u[visible]]=np.flatnonzero(visible)+1
        near=cv2.erode(zbuf,np.ones((3,3),'uint8'))
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            # Fill gaps with the nearest recorded point, without blending identities.
            yy,xx=np.where((near<99)&(near==np.roll(zbuf,(dy,dx),axis=(0,1)))&(idx==0))
            idx[yy,xx]=idx[yy-dy,xx-dx]
        return np.vstack([np.array([[10,25,36]],'uint8'),self.colors])[idx]

    def intro(self,t):
        im=Image.new('RGB',(W,H),INK)
        # Fix a full-size view of the 3D map on the right.
        im.paste(Image.fromarray(self.cloud(t)),(705,48))
        p=ImageDraw.Draw(im)
        put(p,70,84,'SplatGain    /    v3',42,AQUA,True,latin=True)
        put(p,72,169,'第二阶段实验   ·   TUM RGB-D',32,SUB,True)
        put(p,62,338,'相机在走，',85,LIGHT,True)
        put(p,62,457,'地图在更新',85,LIGHT,True)
        p.rectangle((72,559,72+int(516*ease(t*2)),565),fill=AQUA)
        for i,label in enumerate(['找回丢失的相机位置','拦住错误的地图更新','加快网络推理与交付']):
            put(p,77,638+i*72,f'0{i+1}',30,AQUA,True,latin=True)
            put(p,159,638+i*72,label,35,LIGHT,True)
        put(p,1840,911,'desk2   /   230,363 个高斯中心   ·   末图三维旋转展示',26,SUB,anchor='rm')
        return im,p

    def tracking(self,t):
        im,p=still(1)
        c=self.mov['desk2']
        j=round(t*(c.n-1))
        idx=self.d['samples'][j]
        n=int(np.searchsorted(self.d['ids'],idx))
        picture(im,c.get(j),64,243,880)
        card(p,980,243,876,425)
        put(p,1010,279,'新前端轨迹  /  首帧相机坐标 X–Z 投影',26,SUB)
        trail(p,self.v0,len(self.v0)-1,'#36586B',4,0)
        trail(p,self.v0,n,AQUA,6)
        fail=not self.d['previous'][n]
        label='旧版失跟' if fail else '旧版有输出'
        put(p,1010,717,f'观测编号    {idx:03d}',31,LIGHT,True)
        put(p,1822,717,label,32,CORAL if fail else SUB,True,'rm')
        for h,(tag,arr,col) in enumerate([('旧版',self.d['previous'],CORAL),('新版',np.ones(len(self.v0)),AQUA)]):
            y=784+74*h
            put(p,1010,y,tag,31,SUB)
            p.rectangle((1110,y-11,1640,y+11),fill='#4B3134')
            ii=np.flatnonzero(arr)
            for a in np.split(ii,np.flatnonzero(np.diff(ii)>1)+1):
                p.rectangle((1110+530*a[0]/605,y-11,1110+530*(a[-1]+1)/605,y+11),fill=col if h else SLATE)
            x=1110+530*n/605
            p.line((x,y-22,x,y+22),fill=LIGHT,width=4)
            put(p,1824,y,f'{int(arr.sum())} / 605',28,col,True,'rm',True)
        put(p,1011,922,'整段统计   ·   红褐色缺口为没有位置输出的时刻',24,SUB)
        return im,p

    def room(self,t):
        im,p=still(2)
        c=self.mov['room']
        j=round(t*(c.n-1))
        n=int(np.searchsorted(self.r['ids'],self.r['samples'][j]))
        picture(im,c.get(j),64,253,796)
        card(p,902,247,954,540)
        for num,(xy,col) in enumerate(zip(self.roomplot,(LIGHT,CORAL,AQUA))):
            trail(p,xy,len(xy)-1,'#294553',2,0)
        for num,(xy,col) in enumerate(zip(self.roomplot,(LIGHT,CORAL,AQUA))):
            trail(p,xy,n,col,4 if num==0 else 5,9)
            x=960+293*num
            p.rectangle((x,272,x+30,279),fill=col)
            put(p,x+46,275,['动捕参考','上一版 C7','新版全前端'][num],25,col,True)
        put(p,1379,763,'俯视投影  /  轨迹按同一批时刻刚体对齐',23,SUB,anchor='mm')
        put(p,935,866,'21.89 cm',59,CORAL,True,latin=True)
        put(p,1260,864,'→',62,SUB)
        put(p,1370,866,'18.93 cm',59,AQUA,True,latin=True)
        put(p,65,902,'实拍采样回放  ·  误差取三维轨迹的 1,319 个共同参考时刻',25,SUB)
        return im,p

    def maps(self,t):
        im,p=still(3)
        j=round(t*(self.mov['maps'].n-1))
        img=self.mov['maps'].get(j)
        for k,(label,col) in enumerate(zip(['相机实拍','直接提交优化','先用历史观测复核'],(LIGHT,CORAL,AQUA))):
            x=64+k*606
            put(p,x,288,label,37,col,True)
            picture(im,img[:,640*k:640*(k+1)],x,345,580)
        put(p,64,852,f'观测编号   {199+j:03d}     /     同一条恢复后轨迹，同一台相机，两个版本的末图',34,LIGHT,True)
        put(p,64,917,'连续渲染用于观察细节。分数只取留出的 15 个视角。这组使用数值优化，没有调用学习模型。',27,SUB)
        return im,p

    def guard(self,t):
        im,p=still(4)
        if t<.50:
            q=self.q
            for j,(label,name,r) in enumerate(zip(('原融合','直接提交优化','历史复核'),('base','direct','review'),self.meta['scores'])):
                x=64+j*606
                m=q[name+'_mask']
                rgb=np.repeat((cv2.cvtColor(q['rgb'],cv2.COLOR_RGB2GRAY)*.65+38).astype('uint8')[...,None],3,axis=-1)
                rgb[m==0]=(20,37,51)
                rgb[m==4]=(62,140,255)
                cut=int(round(640*ease(t*5)))
                rgb[:,cut:]=q[name][:,cut:]
                put(p,x,265,label,34,[SUB,CORAL,AQUA][j],True)
                picture(im,rgb,x,317,580)
                val=100*int(r[7]['far'])/int(r[7]['valid'])
                put(p,x,820,f'{val:.2f}%',58,[LIGHT,CORAL,AQUA][j],True,latin=True)
            put(p,65,907,'单帧示例   /   第 319 对观测',29,SUB,True)
            p.rectangle((671,894,705,925),fill='#3E8CFF')
            put(p,724,908,'过远像素     ·     预测表面比实测远 10 cm 以上',29,LIGHT,True)
        else:
            put(p,65,270,'全部 15 个留出视角的过远率',33,SUB,True)
            for k,(label,col) in enumerate([('直接提交优化',CORAL),('历史复核',AQUA)]):
                x=1220+335*k
                p.rectangle((x,255,x+27,282),fill=col)
                put(p,x+44,270,label,26,col,True)
            card(p,63,317,1793,371)
            for level in (0,40,80):
                y=613-3*level
                p.line((196,y,1816,y),fill=LINE,width=2)
                put(p,164,y,str(level)+'%',23,SUB,anchor='rm',latin=True)
            for j,(direct,guard) in enumerate(zip(*self.meta['scores'][1:])):
                x=251+j*106
                for k,row in enumerate([direct,guard]):
                    value=100*int(row['far'])/int(row['valid'])
                    h=value*3*ease((t-.5)*10-.07*j)
                    p.rectangle((x-32+34*k,613-h,x-7+34*k,613),fill=[CORAL,AQUA][k])
                put(p,x,652,direct['index'],23,SUB,anchor='mm',latin=True)
            tiles(im,p,t,[('原始融合','11.83%','作为恢复目标的原始水平',LIGHT),
                          ('直接提交','60.10%','错误改图后出现大面积错层',CORAL),
                          ('历史复核','11.81%','降低 48.29 个百分点',AQUA)])
        return im,p

    def loop(self,t):
        im,p=still(5)
        # Actual held views for context, no synthetic improvement maps.
        names=['输入画面','提出编辑','下次观测复核','反馈给跟踪']
        for j,label in enumerate(names):
            x=64+465*j
            card(p,x,257,391,116,fill='#16433F' if t*4>=j else CARD)
            put(p,x+191,314,label,34,AQUA if t*4>=j else SUB,True,'mm')
            if j<3:
                put(p,x+428,314,'→',40,SLATE,anchor='mm')
        card(p,64,425,852,488)
        put(p,105,483,'完整闭环试验中的实际记录',31,SUB,True)
        for j,(name,val) in enumerate([('非查询跟踪','29,304'),('即时精修改图','3,726'),('后续跟踪用到精修图','3,690')]):
            y=590+j*118
            put(p,110,y,name,33,LIGHT,True)
            put(p,861,y,val,57,AQUA if j==2 else LIGHT,True,'rm',True)
        j=min(8,int(t*9))
        k=39+80*j
        rgb,render=self.xyz(k)
        for a,pic in enumerate((rgb,render)):
            x=962+a*454
            put(p,x,469,['实拍','审核版末图回看'][a],29,SUB,True)
            picture(im,pic,x,517,435)
        put(p,967,891,f'画面示例    /    xyz   ·   观测 {k:03d}    /    独立审核试验',24,SUB)
        return im,p

    @lru_cache(maxsize=10)
    def xyz(self,i):
        with np.load(self.base/'xyz'/f'{i:04}.npz',allow_pickle=False) as q:
            return q['rgb'],q['guard']

    def models(self,t):
        im,p=still(6)
        put(p,64,263,'四条序列    ×    三个种子    ×    三种模型     /     36 次完整闭环',34,SUB)
        card(p,64,322,897,575)
        put(p,105,381,'命中深度平均误差    ↓',33,LIGHT,True)
        put(p,916,382,'单位  cm',27,SUB,anchor='rm')
        for j,(label,m,col) in enumerate([('普通 Transformer','plain',CORAL),('MLP','mlp',SUB),
                                           ('几何 Transformer','geo',AQUA)]):
            y=478+130*j
            put(p,109,y,label,33,col,True)
            val=self.meta['stats'][m][0]
            put(p,914,y,f'{val:.3f}',43,col,True,'rm',True)
            fill(p,110,y+44,798,15,val/18*ease(5*t-j*.3),col)
        card(p,996,322,860,575)
        put(p,1035,381,'几何模型与普通 Transformer 逐组比较',31,LIGHT,True)
        lookup={(r['scene'],r['method'],int(r['seed'])):float(r['hit_l1_cm']) for r in self.trials}
        for j,k in enumerate([11,29,47]):
            put(p,1322+201*j,467,'种子 '+str(k),24,SUB,anchor='mm')
        for i,s in enumerate(['desk','desk2','xyz','room']):
            put(p,1040,540+77*i,s,32,LIGHT,True,latin=True)
            for j,k in enumerate([11,29,47]):
                winner=lookup['1_'+s,'geo',k]<lookup['1_'+s,'plain',k]
                x,y=1322+201*j,540+77*i
                card(p,x-85,y-29,170,58,'#18443E' if winner else '#4B3132',10)
                if t>.22+.025*(3*i+j):
                    put(p,x,y,'误差更低' if winner else '误差更高',26,AQUA if winner else CORAL,True,'mm')
        put(p,1036,852,'9 / 12 组更低     ·     平均减少 3.26 毫米',32,AQUA,True)
        put(p,68,927,'三种网络参数量相同。几何模型相对 MLP 平均仅少 0.17 毫米，改用原始投影后 MLP 领先。',25,SUB)
        return im,p

    def tradeoff(self,t):
        im,p=still(7)
        put(p,66,268,'统一完整前端、锚定和输入分辨率     /     允许学习更新完成',31,SUB)
        for j,(label,tag,v1,v2,delta,note,col) in enumerate([
            ('2 cm 正确率    ↑','全部有效深度像素','21.79%','22.57%','提高 0.78 个百分点','有更多像素达到了精细几何标准。',AQUA),
            ('平均深度误差    ↓','两边都有深度的像素','16.798 cm','16.937 cm','增加 1.40 毫米','room 上误差增大，抵消了其他三段的改善。',CORAL)]):
            x=64+j*913
            card(p,x,333,879,550)
            put(p,x+42,401,label,39,LIGHT,True)
            put(p,x+42,462,tag,28,SUB)
            for h,(k,v) in enumerate([('普通融合',v1),('几何模型',v2)]):
                put(p,x+42,559+h*93,k,33,SUB,True)
                put(p,x+819,559+h*93,v,57,LIGHT if h==0 else col,True,'rm',True)
            p.line((x+44,711,x+833,711),fill=LINE,width=2)
            put(p,x+42,768,delta,42,col,True)
            put(p,x+42,837,note,27,SUB)
        put(p,64,929,'普通融合每段一次，学习模型每段三个种子。时间不限，四条轨迹来自同一办公环境。',25,SUB)
        return im,p

    def timing(self,t):
        im,p=still(8)
        put(p,65,265,'同一组模型权重、候选和相机输入    /    每点代表一次决策，单位为毫秒',30,SUB)
        card(p,65,329,1163,556)
        for level in range(0,51,10):
            y=783-7.73*level
            p.line((187,y,1175,y),fill=LINE,width=2)
            put(p,157,y,str(level),26,SUB,anchor='rm',latin=True)
        ix=min(71,1+int(70*ease(t*1.36)))
        for name,col in [('eager_ms',CORAL),('graph_ms',AQUA)]:
            points=[(188+14*j,783-7.73*float(r[name])) for j,r in enumerate(self.samples)]
            trail(p,points,ix-1,col,4,7)
            for x,y in points[:ix]:
                p.ellipse((x-4,y-4,x+4,y+4),fill=col)
        for j in [0,10,20,30,40,50,60,70]:
            put(p,188+14*j,830,str(j+1),24,SUB,anchor='mm',latin=True)
        card(p,1260,329,596,556)
        for j,(name,key,col) in enumerate([('常规推理 · 中位数',0,CORAL),('CUDA Graph · 中位数',1,AQUA)]):
            put(p,1306,396+j*165,name,31,SUB,True)
            put(p,1303,470+j*165,f"{self.meta['speed'][key]:.2f} ms",62,col,True,latin=True)
        p.line((1307,713,1801,713),fill=LINE,width=2)
        put(p,1307,795,'提速 7.78 倍',52,AQUA,True)
        put(p,66,923,'仅计网络决策，剔除初始化。71 次输出、写回地图指纹和永久高斯 ID 逐次一致。',25,SUB)
        return im,p

    def deadline(self,t):
        im,p=still(9)
        put(p,64,264,'250 ms 期限   /   从相机数据就绪，计至精修后的渲染图到达主机',32,SUB)
        for i,(k,tag,c) in enumerate([('eager','常规推理',CORAL),('graph','CUDA Graph',AQUA)]):
            x=64+913*i
            card(p,x,315,879,494)
            put(p,x+40,388,tag,38,LIGHT,True)
            put(p,x+833,388,f'{sum(self.dots[k])} / 144',48,c,True,'rm',True)
            for j,active in enumerate(self.dots[k]):
                row,col=divmod(j,24)
                u=x+50+34*col
                v=478+43*row+17*(row>=3)
                color=c if active and j/144<ease(t*1.65) else '#395263'
                p.ellipse((u-10,v-10,u+10,v+10),fill=color)
            put(p,x+39,765,'上三行是第一轮，下三行是第二轮。每轮 72 次。',25,SUB)
        put(p,65,865,'一个点代表一次建图机会。亮点是按时到达的精修图，灰点包括只收到基础图的情况。',30,LIGHT,True)
        put(p,65,922,'快速跟踪前端，D54 共享工作站。完整前端仍有积压，尚未在 Jetson Orin NX 上实测。',26,SUB)
        return im,p
