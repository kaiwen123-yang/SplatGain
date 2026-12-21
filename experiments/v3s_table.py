"""One comparison sheet from sealed CSVs. Open once the map and corridor tracks have finished."""
from experiments.v3r_table import Sheet, WHITE, INK, num, sign, read, TITLES, SCENES
from experiments.v3s_forks import PUB
from statistics import mean

def lookup(stem,*keys):
    rows=read(PUB/f'{stem}.csv')
    index={tuple(r[k] for k in keys):r for r in rows}
    assert len(index)==len(rows)
    return index

def make():
    agg=lookup('macro','split','arm')
    seq=lookup('scene','scene','arm')
    cor=lookup('corridor','fold','arm')
    test=lookup('paired','arm','control','split','metric')
    short=lookup('assignment_test','split','arm','h')
    seam=lookup('seam','held','method')
    delta=read(PUB/'decisions.csv')
    s=Sheet()
    s.rect(0,0,2512,218,INK)
    s.rect(52,46,11,126,'#55D9BC')
    s.word(95,68,'SplatGain    /    v3s        换掉直接几何方案，长期收益能否保留？',50,WHITE,True)
    s.word(96,135,'七段 TUM RGB-D  ×  三折走廊留出      |      浅绿为预设的条件 Transformer。各场景采用相同的输入相机与查询。',31,'#A9D8DE')
    s.word(96,183,'10 cm 正确率以全部有效深度为分母。命中 MAE、漏面、过近及 LPIPS 越小越好。差值均为百分点。',25,'#D6E4ED')
    s.y=227
    names={'anchor':'直接法复算','ddd':'直接几何优化','ttt':'v3r Transformer','mmm':'v3r 等参数 MLP',
           'go':'GOFusion','joint':'v3q Transformer','plain':'v3s 去显式关系','pool':'v3s 等参数 MLP',
           'shuffle':'v3s 关系错位','short':'v3s 仅第四步','local':'v3s 去跨组注意力','relation':'v3s 条件 Transformer'}
    def metrics(title,note,data):
        s.section(title,note)
        s.row(['方法','点数 / 万','10 cm %','边缘 %','MAE / cm','漏面 %','过近 %','PSNR / dB','SSIM','LPIPS'])
        for j,(name,r) in enumerate(data):
            a=name.removeprefix('limit_')
            s.row([names[a],f"{float(r['points'])/1.e4:.2f}",num(r,'ok10_pct',5),num(r,'edge10_pct'),num(r,'mae_cm'),
                  num(r,'miss_pct'),num(r,'close_pct'),num(r,'psnr'),num(r,'ssim',5),num(r,'lpips',5)],j,a=='relation')
    full=['relation','ddd','pool','plain','ttt','mmm','joint','go']
    metrics('A    真实走廊 · 完整场','仅另外两圈构图。固定 P1 建图与 X1 读出，1,158 个查询含 6 个缺定位。',[(a,cor['0',a]) for a in full])
    metrics('B    真实走廊 · 自研场不超过 125 万个高斯','含补色层。限定末态点数和写入行数，没有配平计算时间和能耗。',
            [('limit_'+a,cor['0','limit_'+a]) for a in full[:6]])
    s.section('C    走廊各折差异','下列为 v3s 条件组减对应方法的正确像素净变化。整圈使用种子 11。')
    s.row(['对照条件','有效参考','10 cm %','减直接法','减同参 MLP','减去关系组','减 v3r'])
    for j,key in enumerate(['','limit_']):
        for i in ['1','2','3','0']:
            r=cor[i,key+'relation']
            count=float(r['valid'])
            diff=lambda a:round(count*(float(r['ok10_pct'])-float(cor[i,key+a]['ok10_pct']))/100)
            s.row([('限点' if key else '完整')+(' · 合并' if i=='0' else ' · 第 '+i+' 圈'),f'{int(count):,}',num(r,'ok10_pct',5)]
                  +[f'{diff(a):+,}' for a in ('ddd','pool','plain','ttt')],int(i),i=='0')
    arms=['relation','ddd','pool','plain','shuffle','local','short','ttt','mmm','joint','go']
    for g,title,note in [('dev','D    TUM 开发回归','四段 fr1 场景等权。81 个查询，先平均 11、29、47 三个种子。'),
                         ('training','E    训练来源回放','三段 fr2、fr3，206 个有效查询。另有 18 个缺动捕参考。')]:
        metrics(title,note,[(a,agg[g,a]) for a in arms])
    s.note('直接法复算与 v3r 的 DDD 逐段地图指纹和每一位正确掩码一致。GOFusion 按自有流程建图，写入与点数不强制配平。')
    s.section('F    逐段正确率','后三段用于训练，不作为泛化证据。外部几何比较受点数与覆盖范围影响。')
    s.row(['场景','查询数','v3s 主组','直接法','同参 MLP','去关系组','v3r','GOFusion','主组减直接'])
    for j,z in enumerate(SCENES):
        t=seq[z,'relation']
        diff=float(t['ok10_pct'])-float(seq[z,'ddd']['ok10_pct'])
        s.row([TITLES[j],t['views']]+[num(seq[z,a],'ok10_pct',4) for a in ('relation','ddd','pool','plain','ttt','go')]+[sign(diff)],j)
    s.section('G    主组配对 · 四段开发序列','同时超过直接法与同参 MLP 才能支持完整主张。表内仅按预设的单项规则判定。')
    s.row(['v3s 条件组减对照','均值差','配对胜','场景胜','种子胜','去 desk2','去一场景最小','去一帧最小','通过'])
    for j,a in enumerate(['ddd','pool','plain','shuffle','local','short','ttt','mmm']):
        t=test['relation',a,'dev','ok10_pct']
        s.row([names[a],sign(t['improvement']),t['wins']+'/12',t['scenes_won']+'/4',t['seeds_won']+'/3',
               sign(t['no_desk2']),sign(t['loo_min']),sign(t['loo_frame_min']),'是' if int(t['stable']) else '否'],j)
    s.section('H    同起点单次干预','相对 D 的局部收益。频次对照在每段同种子内打乱方案的对应位置，保持各类选择次数。')
    s.row(['方法','第 4 步','第 8 步','重排第 4 步','重排第 8 步','第 8 步赢','第 8 步输','保留 D'])
    for j,a in enumerate(['relation','pool','plain','shuffle','short','local']):
        u,v=short['dev',a,'4'],short['dev',a,'8']
        s.row([names[a],sign(u['net_pp']),sign(v['net_pp']),sign(u['shuffled_pp']),sign(v['shuffled_pp']),
               v['improved'],v['worse'],v['base']],j,a=='relation')
    s.note('32 个开发起点 × 3 个种子。局部模板先观测再融合，单次结果不替代整图。已知未来的方案上界仅供诊断。')
    s.section('I    同费用选择与复核','2,316 个窗口。暂写 64、保留 48，均计旧高斯与子点。')
    s.row(['策略','直接 D','换位 L','换动作 A','L+A','精度 P','L+A+P','保留子点','负信号仍留'])
    for j,a in enumerate(['relation','anchor','pool','plain']):
        q=[r for r in delta if r['arm']==a]
        total=lambda k:sum(int(r[k]) for r in q)
        s.row([names[a]]+[f"{total('select_'+k):,}" for k in ('D','L','A','LA','P','LAP')]+[f'{total(k):,}' for k in ('new','negative_kept')],j,a=='relation')
    s.section('J    跨圈约束 · 竞争轨迹','两个候选由各自的构图圈估计。仅作留出匹配检查，没有绝对真值。')
    s.row(['目标圈','匹配数','不接续 cm','接续 cm','选定 cm','选定 P90 cm','20 cm 内 %','角度中位 °'])
    for i in ('1','2','3'):
        u=seam[i,'chosen']
        s.row(['第 '+i+' 圈',u['checked']]+[f"{100*float(seam[i,z]['median_m']):.2f}" for z in ('0.0','1.0','chosen')]
              +[f"{100*float(u['p90_m']):.2f}",num(u,'below20_pct',2),num(u,'median_deg',2)],int(i))
    edge=lookup('edge_summary','split','control','region')
    s.section('K    追加复核 · 局部边缘与整图','使用留出深度定义边缘，只做评分。两列全图贡献按每段各自分母计算后等权平均。')
    s.row(['主组减对照','边缘占比 %','边缘增益','非边缘增益','边缘全图贡献','其余全图贡献','总差'],first=520)
    for j,(g,c) in enumerate((('dev','anchor'),('dev','pool'),('training','anchor'),('training','pool'))):
        u,v=edge[g,c,'edge'],edge[g,c,'interior']
        a,b=float(u['whole_pp']),float(v['whole_pp'])
        name=('开发' if g=='dev' else '训练来源')+' · '+('直接法' if c=='anchor' else '同参 MLP')
        s.row([name,num(u,'pixel_pct',3),sign(u['net_pp']),sign(v['net_pp']),sign(a,6),sign(b,6),sign(a+b,6)],j,False,520)
    s.note('局部边缘为相邻有效深度相差大于 10 cm 的像素。该项在主结果之后追加，不能替代整图主指标或视为薄结构识别。')
    s.note('TUM RGB-D   /   J. Sturm et al.   /   IROS 2012      ·      走廊三折来自同一地点。单板开销与新地点确认仍待验证。')
    assert s.y<9300
    image=s.page.crop((0,0,2512,s.y+42))
    image.save(PUB/'comparison.png',optimize=True)
    print('sheet',image.size)
if __name__=='__main__':make()
