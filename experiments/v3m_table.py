"""One evidence sheet: comparable groups up top, every real sequence below."""
from PIL import Image,ImageDraw
from experiments.v3m_film import PUB,COR,TITLES,SCENES,label,read
from pathlib import Path

NAVY='#102439'
GRAY='#536879'
TEAL='#00796F'
BLUE='#1C4D75'
PAPER='#FFFFFF'
MUTED='#EDF3F6'
MINT='#DDF5EF'
ORANGE='#A94D1D'
LINE='#D9E4EC'
NAMES={'trace':'v3l  原版系统','v3l':'v3l  旧权重同条件','dual':'v3m  Transformer','mlp':'等参数 MLP',
       'direct':'直接规则','go':'GOFusion','lock':'v3m  锁定位置','oldsite':'v3m  旧候选','noaudit':'v3m  无撤销',
       'mlplock':'MLP  锁定位置','rulelock':'直接规则  锁定位置','plain':'仅普通融合'}
MAIN=['dual','direct','mlp','v3l','trace','go']


def table():
    scene=read(PUB/'by_scene.csv')
    full=read(PUB/'corridor.csv')
    limit=full
    macro=read(PUB/'macro.csv')
    w=2220
    im=Image.new('RGB',(w,3850),PAPER)
    d=ImageDraw.Draw(im)
    def word(x,y,s,size=27,fill=NAVY,bold=False,anchor='lm'):
        label(d,(x,y),s,size,fill,bold,anchor)
    def rect(x,y,r,b,col):d.rectangle((x,y,r,b),fill=col)
    def num(r,k,n):return f"{float(r[k]):.{n}f}"
    def val(xs,y,items,ink=NAVY,size=27,b=False):
        for x,item in zip(xs,items,strict=True):word(x,y,item,size,ink,b,'rm')
    rect(0,0,w,189,NAVY)
    rect(53,44,63,145,'#64E2CA')
    word(93,66,'SplatGain v3m     /     纠错、误改与延迟撤销',49,PAPER,True)
    word(94,136,'共同估计位姿与查询视角     ·     七段 TUM RGB-D     ·     三折整圈留出     ·     每窗 204 个候选，最多 64 个动作',28,'#C6D8E7')
    word(2160,70,'IROS    /    2026.12.20',26,'#73E5D3',True,'rm')
    x=[666,876,1085,1287,1487,1640,1824,1988,2155]
    y=222
    word(66,y,'方法与评估范围',28,NAVY,True)
    val(x,y,['点数 / 万','MAE ↓','截断 ↓','10 cm 内 ↑','边缘 10 cm ↑','漏面 ↓','PSNR ↑','SSIM ↑','LPIPS ↓'],NAVY,26,True)
    y+=32
    def group(name,detail,rows,order,prefix=''):
        nonlocal y
        rect(52,y,2168,y+49,'#DFE9F1')
        word(68,y+24,name,26,BLUE,True)
        word(2146,y+24,detail,24,GRAY,False,'rm')
        y+=50
        for j,key in enumerate(order):
            r,=[r for r in rows if r['arm']==prefix+key]
            if key=='dual':rect(52,y,2168,y+48,MINT)
            elif j%2==0:rect(52,y,2168,y+48,'#F6F9FB')
            c=TEAL if key=='dual' else NAVY
            word(72,y+24,NAMES[key],26,c,key=='dual')
            vals=[f"{(float(r['points']) if 'points' in r else float(r['geometry'])+float(r['colour']))/10000:.2f}"]
            vals+=[num(r,k,n) for k,n in [('mae_cm',5),('capped_cm',4),('ok10_pct',3),('edge10_pct',3),
                                          ('miss_pct',3),('psnr',4),('ssim',4),('lpips',4)]]
            val(x,y+24,vals,c,26,key=='dual')
            y+=49
        y+=10
    group('A     TUM 开发检验   /   fr1 四段','81 个查询均可评分    ·    逐段等权    ·    学习组 3 个种子',
          [r for r in macro if r['split']=='dev'],MAIN)
    group('B     TUM 训练内回放   /   fr2 与 fr3 三段','224 个查询中 206 个有参考    ·    不作新场景证据',
          [r for r in macro if r['split']=='training'],MAIN)
    group('C     走廊完整图   /   轮流留出一整圈','1,158 个查询    ·    含 6 次定位缺失    ·    学习组固定种子 11',
          [r for r in full if r['fold']=='0'],MAIN+['oldsite','noaudit'])
    group('D     走廊限点实验   /   几何和颜色共用 125 万点上限','与 C 相同查询    ·    全部方法按相同位置准入',
          [r for r in limit if r['fold']=='0'],['dual','direct','mlp','v3l'],'limit_')
    group('E     不补位消融   /   fr1 四段','锁定 64 个机会    ·    拒绝后空置，各方法实际写入数不同',
          [r for r in macro if r['split']=='dev'],['lock','mlplock','rulelock','plain'])
    word(58,y+18,'深度误差以 cm 计，MAE 仅统计命中。截断误差把漏面计作 100 cm。10 cm 正确率、边缘正确率和漏面率以 % 计。',23,GRAY)
    word(58,y+56,'PSNR 以 dB 计。走廊总分汇合有效像素，感知量按帧平均。底色只标记 v3m。小数位用于追踪差异，不表示显著性。',23,GRAY)
    y+=102
    rect(52,y,2168,y+4,NAVY)
    y+=49
    word(66,y,'逐序列对照',34,NAVY,True)
    word(2160,y,'每行沿用同一查询集    ·    走廊缺失定位保留失败值',23,GRAY,False,'rm')
    y+=40
    x2=[655,845,1045,1244,1440,1714,1932,2148]
    rect(54,y,2167,y+50,NAVY)
    word(68,y+25,'序列或留出圈',26,PAPER,True)
    word(994,y+25,'10 cm 内正确率   /   %    ↑',26,PAPER,True,'mm')
    word(1890,y+25,'全图 PSNR   /   dB    ↑',26,PAPER,True,'mm')
    y+=51
    word(69,y+21,'可评分数 / 计划数',23,GRAY)
    val(x2,y+21,['v3m','v3l 原版','GOFusion','直接规则','MLP','v3m','v3l 原版','GOFusion'],BLUE,24,True)
    y+=46
    for k in range(10):
        if k<7:
            rows={r['arm']:r for r in scene if r['scene']==SCENES[k]}
            name=TITLES[k].replace('long office household','long office')
            note=rows['trace']['views']+' / '+rows['trace']['planned']
        else:
            rows={r['arm']:r for r in full if r['fold']==str(k-6)}
            name=f'走廊   /   第 {k-6} 圈'
            note=rows['trace']['views']+' / '+rows['trace']['views']
        if k%2==0:rect(53,y,2167,y+44,'#F0F5F8')
        if k in (4,7):rect(53,y,2167,y+2,'#BCCFDB')
        word(68,y+22,name,24,NAVY,True)
        word(440,y+22,note,22,GRAY,False,'rm')
        xs=['dual','trace','go','direct','mlp']
        val(x2,y+22,[num(rows[a],'ok10_pct',4) for a in xs]+[num(rows[a],'psnr',3) for a in xs[:3]],NAVY,25)
        y+=45
    y+=30
    word(58,y,'TUM 采用同一冻结轨迹。GOFusion 适配至 160 × 120，走廊沿用 640 × 480。外部方法的点数和优化量独立。',23,GRAY)
    word(58,y+38,'旧权重同条件指 v3l 接入 v3m 选点或同一审核节奏。原版 v3l 保留原流程。三折共享一次走廊采集。',23,TEAL,True)
    return im.crop((0,0,w,y+83))


if __name__=='__main__':
    img=table()
    img.save(PUB/'comparison.png')
    img.thumbnail((1170,1420))
    img.save(COR/'sheet.jpg',quality=92)
