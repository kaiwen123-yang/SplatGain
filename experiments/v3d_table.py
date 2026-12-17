"""Single results board for independent systems, with all denominators visible."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from PIL import Image,ImageDraw
from experiments.v3b_show import INK,AQUA,GOLD,LIGHT,LINE,SUB,put,fonts
from experiments.v3c_board import NAMES
from experiments.v3d_run import ORDER
from experiments.v3d_verify import BASE,check

COLUMNS=[
    ('coverage_pct','输出率 ↑','%',2,1),
    ('issued_ate_cm','首发 ATE ↓','cm',2,-1),('final_ate_cm','末态 ATE ↓','cm',2,-1),
    ('issued_rpe_mm','平移 RPE ↓','mm',2,-1),
    ('hit_l1_cm','深度误差 ↓','cm',2,-1),('ok2_pct','2 cm 内 ↑','%',2,1),
    ('miss_pct','漏面 ↓','%',2,-1),('psnr_db','PSNR ↑','dB',2,1),
    ('elapsed_s','总耗时 ↓','秒',1,-1),('adapter_s','其中适配','秒',1,0),
    ('without_adapter_s','扣适配后','秒',1,0),('valid_fps','吞吐 ↑','位姿/秒',2,1),
    ('gpu_mib','显存 ↓','MiB',0,-1),('rss_mib','内存 ↓','MiB',0,-1)]


def board(pairs):
    width,h=3228,1825
    im=Image.new('RGB',(width,h),INK)
    p=ImageDraw.Draw(im)
    put(p,58,56,'SplatGain     /     GOFusion',44,LIGHT,True,latin=True)
    put(p,width-58,56,'TUM RGB-D     ·     D54    /    RTX PRO 6000 Blackwell',33,SUB,True,'rm')
    put(p,54,155,'七条真实序列，各自跟踪、各自建图',67,LIGHT,True)
    put(p,56,250,'上行    SplatGain    /    全量跟踪、改锚、D5',34,AQUA,True)
    put(p,1040,250,'下行    GOFusion    /    OKVIS + 当帧深度投影的虚拟右图',34,GOLD,True)
    put(p,width-56,250,'无输入位姿    ·    每法每段一次',32,SUB,True,'rm')
    p.rounded_rectangle((38,309,width-38,417),12,fill='#1F3A4B')
    put(p,68,342,'序列',32,LIGHT,True)
    put(p,68,391,'跟踪输入  /  评分视角',26,SUB)
    for j,(k,title,unit,n,sign) in enumerate(COLUMNS):
        x=581+j*198
        put(p,x,342,title,28,LIGHT,True,'rm',limit=195)
        put(p,x,390,unit,25,SUB,False,'rm')
    for i in range(8):
        summary=i==7
        y=423+i*143
        if i%2==0 or summary:
            p.rectangle((38,y,width-38,y+141),fill='#204050' if summary else '#102430')
        p.line((38,y,width-38,y),fill=LINE,width=2)
        if summary:
            name='七段等权平均'
            note='帧数按序列合计'
            pair=[{k:mean(float(r[arm][k]) for r in pairs) for k,*_ in COLUMNS} for arm in (0,1)]
        else:
            pair=pairs[i]
            name=NAMES[pair[0]['scene']]
            note=f"{int(pair[0]['attempts']):,} 帧  /  {pair[0]['scored']} 视角"
        if len(name)>20:
            name='fr3/long_office¹'
        put(p,66,y+46,name,34,LIGHT,True,limit=355)
        put(p,65,y+100,'12,028 帧  /  287 视角' if summary else note,26,SUB,limit=338)
        for j,(k,title,unit,n,sign) in enumerate(COLUMNS):
            x=581+j*198
            vals=[float(r[k]) for r in pair]
            for idx,color in enumerate([AQUA,GOLD]):
                win=sign*(vals[idx]-vals[1-idx])>0
                value='—' if k=='adapter_s' and idx==0 else f'{vals[idx]:,.{n}f}'
                put(p,x,y+45+idx*54,value,37,color,win,'rm',True,limit=184)
    notes=[
        '¹ fr3/long_office_household。颜色区分方法，粗体是该指标较好的一方。相同 RGB-D 输入与内参，留出视角不参与任何一侧的定位或更新。',
        '首发 ATE 取各时间戳首次输出，末态取最后修订值。两者在相同有效时刻做刚体对齐，不调整尺度。平移 RPE 按相邻匹配时刻计算。',
        '深度按首个共同有效相机确定各自的地图坐标，统一限幅投影。2 cm 正确率计入漏面。GOFusion 使用自制的单帧输入适配，不代表官方 TUM 协议。',
        '程序时间含适配、跟踪、建图、终态优化及保存。吞吐按实际输出位姿数计算。显存为相对空闲的峰值增量，内存为进程峰值 RSS。']
    for j,t in enumerate(notes):
        put(p,60,1614+j*54,t,28,SUB,limit=2704)
    return im


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fonts',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    fonts(args.fonts)
    board([check(BASE/s,s) for s in ORDER]).save(args.out/'SplatGain-GOFusion-independent.png')
