"""Static evidence plot using public aggregate receipts only."""
import csv
from pathlib import Path
import numpy as np


def draw(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import FuncFormatter
    available = {f.name for f in fontManager.ttflist}
    family = next(k for k in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if k in available)
    plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':11})
    def read(name):
        with (root/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    ink,sub,blue,orange,grey = '#142D43','#425C70','#007666','#B04422','#5F7286'
    fig = plt.figure(figsize=(13.2,6.7), facecolor='white')
    def label(x,y,s,size=11,color=ink,weight='normal'):
        fig.text(x,y,s,fontsize=size,color=color,weight=weight)
    label(.045,.93,'SplatGain    /    v3g                                        IROS  研究核验                                          2026.12.20',11,sub)
    label(.045,.842,'保留更早的观测能减小跨圈错位，历史审核的收益仍不稳定',21,ink,'bold')
    label(.045,.74,'A    三圈走廊的重访错位',15,ink,'bold')
    label(.545,.74,'B    几何 Transformer 的审核效果',15,ink,'bold')
    label(.045,.682,'每个点代表一种采样起点或随机种子，越靠左越好。',11,sub)
    label(.545,.682,'与同数量、同操作类型的随机保留相比，正值表示审核更好。',11,sub)
    ax = fig.add_axes([.16,.29,.315,.326])
    bx = fig.add_axes([.635,.29,.307,.326])
    for a in (ax,bx):
        a.spines[:].set_visible(False)
        a.tick_params(axis='both',length=0,pad=9,labelcolor=sub)
        a.grid(axis='x',color='#DFE7ED',lw=.9)
        a.set_axisbelow(True)
    group = [read('graphs')[:1], [r for r in read('sensitivity') if r['bank'].startswith('phase')],
             [r for r in read('sampling') if r['bank'].startswith('reservoir')],
             [r for r in read('offsets') if r['bank'].startswith('offset')]]
    for y,(rows,color) in enumerate(zip(group,[grey,grey,grey,blue])):
        v = sorted(float(r['median_m']) for r in rows)
        ax.hlines(y,min(v),max(v),color=color,alpha=.4,lw=2.6)
        ax.scatter(v,[y+(.084*(-1)**j if len(v)>1 else 0) for j in range(len(v))],
                   color=color,edgecolors='white',linewidths=.6,s=45,zorder=5)
        if y==3:
            ax.text(3.5,y,'0.82 – 2.61 m',va='center',color=blue,fontsize=11,weight='bold')
        if y==0:
            ax.text(v[0]-.7,y,'18.54 m',va='center',ha='right',color=grey)
    ax.set(yticks=range(4),yticklabels=['原恢复版','固定每 4 锚取 1','随机保留','每 8 锚择优取 1'],
           xlim=(-.3,20.5),ylim=(3.46,-.5),xticks=[0,5,10,15,20])
    ax.set_xlabel('411 对留出重访的错位中位数（米）',color=sub,labelpad=9)
    hard = [r for r in read('hard') if r['method']=='geo']
    bx.axvline(0,color=ink,lw=1.3)
    for j,scene in enumerate(('1_desk','1_xyz')):
        for k,seed in enumerate(('11','29','47')):
            def avg(v):
                rows = [r for r in hard if r['scene']==scene and r['seed']==seed and int(r['veto'])==v]
                return sum(float(r['gain_sum']) for r in rows)/sum(int(r['valid']) for r in rows)
            delta = avg(1)-np.mean([avg(v) for v in (2,3,4)])
            y = 4*j+k
            color = blue if delta>0 else orange
            bx.hlines(y,0,delta,color=color,lw=2)
            bx.scatter([delta],[y],s=45,color=color)
            bx.text(delta+(.006 if delta>0 else -.006),y,f'{delta:+.3f}',va='center',
                    ha='left' if delta>0 else 'right',color=color,fontsize=10)
    bx.set(yticks=[0,1,2,4,5,6],yticklabels=[f'{s}   {n}' for s in ('desk','xyz') for n in (11,29,47)],
           xlim=(-.143,.112),ylim=(6.6,-.6),xticks=[-.1,-.05,0,.05,.1])
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'))
    bx.set_xlabel('后续观测的局部收益差（毫米等价量 / 有效位置）',color=sub,labelpad=9)
    label(.045,.105,'走廊只优化了离线轨迹，尚未按新轨迹重建地图。',11,ink)
    label(.545,.105,'六组配对中两组为正。每组取三次随机保留的均值作对照。',11,ink)
    label(.045,.05,'同一实录的起点变化不能作为独立场景重复。',10,sub)
    label(.545,.05,'局部代价包含深度、覆盖和颜色，不能换算成整图深度误差。',10,sub)
    fig.savefig(root/'findings.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    draw(Path('results/v3g'))
