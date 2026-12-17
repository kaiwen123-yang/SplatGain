"""Sequence-level matched table and offline metric explorer, numeric records only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from PIL import Image,ImageDraw
from experiments.v3c_across import ROOT,MAIN,collect,aggregate,differences,INDICATORS,HIGH
from experiments.v3b_report import save,read
from experiments.v3b_show import INK,CARD,LINE,AQUA,GOLD,SUB,LIGHT,fonts,put
from experiments.v3c_table import GROUPS

NAMES={'1_desk2_recovery':'fr1/desk2 恢复轨迹','3_long_office_household':'fr3/long_office_household'}
NAMES.update({s:'fr'+s.replace('_','/',1) for s in MAIN if s not in NAMES})
COLS=[('hit_l1_cm','命中误差 ↓','厘米',2),('ok2_pct','2 cm 内 ↑','%',2),
      ('miss_pct','漏面 ↓','%',2),('psnr_db','PSNR ↑','dB',2),('elapsed_s','总耗时 ↓','秒',2),
      ('gpu_mib','显存增量 ↓','MiB',0),('rss_mib','内存峰值 ↓','MiB',0),('rgb_ms','渲染 P50 ↓','毫秒',3)]


def pairs_by_scene(rows):
    pairs={}
    for row in rows:
        scene=row['scene']
        variant=row['variant']
        key=scene if variant=='equal' else scene+'__'+variant
        pairs.setdefault(key,{})[row['method']]=row
    if any(set(v)!={'sg','go'} for v in pairs.values()):
        raise ValueError('method not paired')
    return pairs


def means(pairs):
    return {m:{k:mean(pair[m][k] for pair in pairs) for k in INDICATORS} for m in ('sg','go')}


def compare_table(rows):
    data=pairs_by_scene(rows)
    keys=[k for k in data if data[k]['sg']['category']=='standard']
    extra=[k for k in data if k not in keys]
    alt=list(keys)+['macro']+extra
    h=568+148*len(alt)
    im=Image.new('RGB',(2272,h),INK)
    p=ImageDraw.Draw(im)
    put(p,56,56,'SplatGain   /   GOFusion',39,LIGHT,True,latin=True)
    put(p,2210,56,'TUM RGB-D    ·    D54    /    2026.12.17',28,SUB,True,'rm')
    put(p,52,143,f'{len(keys)} 条同配置序列，逐段看建图效果和成本',58,LIGHT,True)
    put(p,56,225,'上行  SplatGain   ·   C7 + D5',30,AQUA,True)
    put(p,664,225,'下行  GOFusion   ·   完整积分与全局精修',30,GOLD,True)
    put(p,2209,225,'同轨迹，同输入，每种方法各跑 4 次',29,SUB,anchor='rm')
    p.rounded_rectangle((40,275,2232,380),10,fill='#203C4B')
    put(p,65,310,'场景',32,LIGHT,True)
    put(p,65,351,'建图帧数   /   评分视角',24,SUB)
    for j,(_,title,unit,_) in enumerate(COLS):
        right=628+j*222
        put(p,right,309,title,29,LIGHT,True,'rm',limit=216)
        put(p,right,351,unit,24,SUB,anchor='rm')
    for idx,key in enumerate(alt):
        y=385+idx*148
        main=key=='macro'
        if main:
            pair=means([data[s] for s in keys])
            name='同配置等权平均'
            note=f'共 {sum(data[s]["sg"]["scored"] for s in keys)} 个不同评分视角'
        else:
            pair=data[key]
            r=pair['sg']
            name=NAMES[r['scene']]
            note=f'{r["writes"]} 帧    /    {r["scored"]} 视角'
            if r['variant']!='equal':
                note='重开帧诊断    '+note
            elif r['category']!='standard':
                note='补充    '+note
        if main or idx%2==0:
            p.rectangle((40,y,2232,y+144),fill='#204050' if main else '#102431')
        p.line((40,y,2232,y),fill=LINE,width=2)
        put(p,65,y+47,name,27 if len(name)>20 else 33,LIGHT,True,limit=385)
        put(p,65,y+102,note,24,SUB,limit=370)
        for j,(k,_,_,dec) in enumerate(COLS):
            for dy,method,color in [(46,'sg',AQUA),(102,'go',GOLD)]:
                num=pair[method][k]
                better=(num>pair['go' if method=='sg' else 'sg'][k]) if k in HIGH else (num<pair['go' if method=='sg' else 'sg'][k])
                put(p,628+j*222,y+dy,f'{num:,.{dec}f}',37,color,better,'rm',True)
    y=385+148*len(alt)
    for i,t in enumerate([
        '精度按每段四次均值汇总，资源和时间取四次中位数。青色与金色区分方法，粗体表示同一指标占优。补充或诊断组不进平均。',
        'desk2 原 C7 有 19 个建图时刻无姿态。fr2/desk 有 18 个留出视角缺动捕。命中误差只计有预测的位置，2 cm 正确率包含漏面。',
        '同一台 RTX PRO 6000 工作站，建图耗时含启动、末尾优化与保存，排除共同跟踪。渲染耗时含传回主机。无 Jetson 同板结论。']):
        put(p,60,y+40+i*52,t,26,SUB,limit=2170)
    return im


def bundle(rows):
    pairs=pairs_by_scene(rows)
    metrics=[list(spec) for label,group in GROUPS for spec in group]
    metrics.extend([['ok10_pct','深度在 10 cm 内 ↑','%',2,1,'pp'],
                    ['near_pct','过近率 ↓','%',2,-1,'pp'],['far_pct','过远率 ↓','%',2,-1,'pp'],
                    ['moment_cm','加权平均深度误差 ↓','cm',2,-1,'diff'],
                    ['raw_cm','不做投影限幅的误差 ↓','cm',2,-1,'diff']])
    result={}
    for k,pair in pairs.items():
        row=pair['sg']
        scene=row['scene']
        src=ROOT/'desk' if scene=='1_desk' else ROOT/'series'/scene/row['variant']
        native=ROOT/'series/native'/(scene+'_'+row['variant']+'.csv')
        blank=sum(int(x['native_max'])==0 for x in read(native)) if native.exists() else None
        rounds=read(src/'runs.csv')
        name=NAMES[scene]+(' · 重开帧诊断' if row['variant']!='equal' else '')
        result[k]=dict(name=name,blank=blank,sg=pair['sg'],go=pair['go'],
            rounds=[{field:r[field] for field in ('method','trial','hit_l1_cm','ok2_pct','miss_pct','elapsed_s','gpu_mib')} for r in rounds])
    return dict(scenes=result,metrics=metrics)

PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SplatGain × GOFusion　真实序列逐项对照</title>
<style>
:root{--sea:#006854;--amber:#944909;--ink:#163442;--line:#d5e2e6}
*{box-sizing:border-box}body{font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;margin:0;color:var(--ink);background:#eff4f6;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:35px 4%}h1{font-size:clamp(26px,4vw,42px);line-height:1.3;margin:13px 0}
h2{font-size:21px;margin:0 0 10px}p{margin:8px 0}.top{font-size:14px;letter-spacing:1px;color:var(--sea);font-weight:bold}
.filters{display:flex;gap:16px;align-items:end;flex-wrap:wrap;margin:20px 0}
label{display:grid;gap:5px;font-weight:bold}
select,button{background:white;border:1px solid #aac0c7;padding:9px 15px;font:inherit;color:inherit;border-radius:9px}
button{cursor:pointer}button:hover{background:#edf7f4}
section{background:white;border-radius:15px;margin:15px 0;padding:20px;border:1px solid var(--line);overflow:auto}
section.header{color:white;background:#112e40;border:0;padding:22px 25px}
#hero{font-size:22px;font-weight:700;margin:0 0 8px}#note{color:#c9dbe3;font-size:15px}
table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap}
th,td{border-bottom:1px solid #dde8ec;padding:9px 11px;text-align:right}
th{background:#ecf3f5}th:first-child,td:first-child{text-align:left}
.sg{color:var(--sea)}.go{color:var(--amber)}
.win{font-weight:750;background:#f2f8f6}.go.win{background:#fff6ea}
small,footer,.hint{font-size:14px;color:#4b6570}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.cols section{margin:0;min-width:0}
.bar{position:relative;margin:13px 0;display:grid;grid-template-columns:136px 1fr 77px;gap:7px;align-items:center}
.rail{height:12px;background:#e3edf0;border-radius:4px;overflow:hidden}.rail span{height:100%;display:block}
.bar b{text-align:right;font-size:15px}
@media(max-width:800px){main{padding:20px 10px}.cols{grid-template-columns:1fr}section{padding:15px}td,th{padding:8px 6px}.bar{grid-template-columns:120px 1fr 72px}}
</style></head>
<body><main>
<div class="top">RGB-D　/　TUM　·　D54　·　2026.12.17</div>
<h1><span class="sg">SplatGain</span> 与 <span class="go">GOFusion</span> 同轨建图对照</h1>
<p>同一组 RGB-D 帧和 C7 自估相机。SplatGain 用 D5 优化 32 步，GOFusion 用完整积分修正版，开启深度、法向和全局优化。各跑四次。</p>
<div class="filters"><label>选择场景或汇总范围<select id="scene"></select></label>
<label>逐段对比指标<select id="metric"></select></label><button id="reset" type="button">回到同配置平均</button></div>
<section class="header" role="status"><div id="hero"></div><div id="note"></div></section>
<div class="cols"><section id="bars"></section><section id="context"></section></div>
<section><h2>逐段结果</h2><p class="hint">指标可在页首切换。写入数为双方实际积分帧数。评分数为具备参考位姿的留出视角数。加粗表示该指标较好。</p>
<table id="scenes"></table></section>
<section><h2 id="heading"></h2><p class="hint">差值以 GOFusion 为基准，按未舍入数据计算。数值的正负表示增减，箭头表示优劣方向。</p><table id="metrics"></table></section>
<section id="runbox"><h2>四轮独立运行记录</h2><table id="rounds"></table></section>
<footer><p>所有彩色与几何读数均来自封存末图，评估为 640 × 480。颜色分别使用原生渲染器，深度用同一首次命中规则。2 cm 正确率包含漏面。共同命中误差只统计双方均有预测的像素。另保留不做投影限幅和加权平均深度读数。</p>
<p>同卡顺序测量，进程启动到退出含建图、末尾优化和保存。计时排除共同轨迹估计及事后评分。初始融合的内部采样和地图密度不同。显存扣除空闲基线，NVML 每 10 ms 采样。CPU 为同一组 8 个逻辑核。此处不含 Transformer、独立 SLAM 角逐或 Jetson 实测。</p>
<p>单段质量取四次平均，时间与资源取四次中位数。跨段再按序列等权。fr1 四段共用办公室。fr2 与 fr3 是既有训练或开发空间。四次重复不能视为四个独立场景。</p>
<p>在 room 上，外部程序预跑的原生导出有 41/169 张全黑。desk2 主表采用原 C7 可用的 59 帧。额外 78 帧恢复轨迹上，GOFusion 两个构建均在 77 次积分后中止，这次补充对比无配对分数。fr2/desk 有 18 个留出时刻缺少参考。以上都保留在试验记录中。</p></footer>
</main><script>
const data=__BUNDLE__, ids=Object.keys(data.scenes), get=id=>document.getElementById(id);
const metrics=data.metrics, main=ids.filter(i=>data.scenes[i].sg.category==='standard');
const choices={all:main,noroom:main.filter(i=>i!=='1_room'),full:main.filter(i=>!['1_desk2','1_room'].includes(i)),new:main.filter(i=>i!=='1_desk')};
function options(id,items){get(id).innerHTML=items.map(([k,title])=>'<option value="'+k+'">'+title+'</option>').join('')}
options('scene',[['all','同配置序列等权平均'],['new','仅本轮新增的同配置序列'],['noroom','敏感性 · 排除 room'],['full','敏感性 · 排除 room 与 desk2'],...ids.map(k=>[k,data.scenes[k].name])]);
options('metric',metrics.map(r=>[r[0],r[1]]));
get('metric').value='hit_l1_cm';
const fmt=(v,n)=>v.toLocaleString('zh-CN',{minimumFractionDigits:n,maximumFractionDigits:n});
function values(list,m){
 return ['sg','go'].map(k=>list.reduce((v,i)=>v+Number(data.scenes[i][k][m]),0)/list.length)
}
function cells(list,spec){
 let [m,label,unit,digits,sign,type]=spec,[x,y]=values(list,m);
 const desc=v=>fmt(v,digits)+(unit?' '+unit:'');
 const amount=type==='relative'?(y?100*(x/y-1):null):x-y;
 const diff=amount===null?'无基数':(amount>0?'+':'')+fmt(amount,type==='relative'?1:digits)+(type==='pp'?' 个百分点':type==='relative'?'%':' '+unit);
 return '<td class="sg '+((x-y)*sign>0?'win':'')+'">'+desc(x)+'</td><td class="go '+((y-x)*sign>0?'win':'')+'">'+desc(y)+'</td><td>'+diff+'</td>';
}
const header=(columns)=>'<thead><tr>'+columns.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead>';
function draw(){
 const key=get('scene').value,item=data.scenes[key],list=item?[key]:choices[key],name=get('scene').selectedOptions[0].text;
 const metric=metrics.find(r=>r[0]===get('metric').value);
 let [m,label,unit,n,sign]=metric,[x,y]=values(list,m);
 const count=list.filter(i=>{let a=values([i],m);return (a[0]-a[1])*sign>0}).length;
 get('hero').textContent=name+'　/　'+label+'　'+fmt(x,n)+' vs '+fmt(y,n)+' '+unit;
 get('note').textContent=(sign?'SplatGain 在 '+count+' / '+list.length+' 段该指标占优。':'仅比较规模。')+' 先列 SplatGain，后列 GOFusion。'+(item&&item.sg.category!=='standard'?' 此组单独报告，不计入主平均。':'');
 get('bars').innerHTML='<h2>'+label+'　'+unit+'</h2>'+['SplatGain','GOFusion'].map((s,j)=>'<div class="bar"><span>'+s+'</span><div class="rail"><span style="background:'+(j?'#cc853f':'#138c77')+';width:'+100*[x,y][j]/Math.max(x,y,1e-9)+'%"></span></div><b>'+fmt([x,y][j],n)+'</b></div>').join('')+'<small>条形长度从零起算。指标方向见箭头。</small>';
 let info='';
 if(item){
  let a=item.sg,b=item.go;
  info='<p>建图 '+a.writes+' / '+a.scheduled+' 次，留出视角 '+a.scored+' / '+a.queries+' 个有参考。</p><p>D5 的 32 步实际选到 '+a.seen+' 张不同地图观测。GOFusion 的关键帧数中位数为 '+b.go_keyframes+'。两种计数含义不同。</p>';
  if(item.blank!==null)info+='<p>GOFusion 预跑原生输出中全黑 '+item.blank+' / '+a.writes+' 张。该项单独检查，不是正式评分。</p>';
 }else{
  info='<p>本范围共 '+list.reduce((t,k)=>t+data.scenes[k].sg.scored,0)+' 个不同评分视角。补充恢复轨迹和不同构建的诊断结果单列。</p><p>切换到单段可查看每轮耗时、显存和有效帧数。</p>';
 }
 get('context').innerHTML='<h2>读数范围</h2>'+info;
 get('scenes').innerHTML=header(['序列','写入','评分','SplatGain','GOFusion','差值'])+'<tbody>'+ids.map(i=>{
   const r=data.scenes[i];
   return '<tr><td>'+r.name+'</td><td>'+r.sg.writes+'/'+r.sg.scheduled+'</td><td>'+r.sg.scored+'/'+r.sg.queries+'</td>'+cells([i],metric)+'</tr>'
 }).join('')+'</tbody>';
 get('heading').textContent=name+'　/　全部指标';
 get('metrics').innerHTML=header(['指标','SplatGain','GOFusion','差值','自研占优段数'])+'<tbody>'+metrics.map(s=>{
   const w=list.filter(i=>{const v=values([i],s[0]);return (v[0]-v[1])*s[4]>0}).length;
   return '<tr><td>'+s[1]+'</td>'+cells(list,s)+'<td>'+(s[4]?w+' / '+list.length:'—')+'</td></tr>'
 }).join('')+'</tbody>';
 get('runbox').hidden=!item;
 if(item)get('rounds').innerHTML=header(['执行顺序','方法','深度误差 cm','2 cm %','漏面 %','耗时 s','显存 MiB'])+'<tbody>'+item.rounds.map(r=>'<tr><td>'+(Number(r.trial)+1)+'</td><td>'+(r.method==='sg'?'SplatGain':'GOFusion')+'</td>'+['hit_l1_cm','ok2_pct','miss_pct','elapsed_s','gpu_mib'].map(k=>'<td>'+fmt(Number(r[k]),k==='gpu_mib'?0:2)+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
for(const k of ['metric','scene'])get(k).addEventListener('change',draw);
get('reset').addEventListener('click',()=>{get('metric').value='hit_l1_cm';get('scene').value='all';draw()});
draw();
</script></body></html>
"""


def html(rows):
    return PAGE.replace('__BUNDLE__',json.dumps(bundle(rows),ensure_ascii=False,allow_nan=False,separators=(',',':')))


def sensitivity(rows):
    contrasts=differences(rows)
    for k,exclude in [('all',set()),('new',{'1_desk'}),('no_room',{'1_room'}),
                      ('no_room_or_desk2',{'1_room','1_desk2'})]:
        selected=[r for r in contrasts if r['scene'] not in exclude]
        for item in aggregate(selected):
            yield dict(group=k,**item)
    # A separate robustness check replaces the broken track in both arms.
    recovered=[r for r in contrasts if r['scene']=='1_desk2_recovery' and r['variant']=='equal']
    if recovered and any(r['scene']=='1_desk2' and r['category']=='standard' for r in contrasts):
        selected=[r for r in contrasts if r['scene']!='1_desk2' and r['category']=='standard']
        for item in aggregate(selected+[dict(recovered[0],category='standard')]):
            yield dict(group='replace_desk2_with_recovery',**item)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    fonts(a.fonts)
    rows=collect()
    compare_table(rows).save(a.out/'SplatGain-GOFusion-TUM.png')
    (a.out/'compare.html').write_text(html(rows),encoding='utf8')
    save(a.out/'sensitivity.csv',list(sensitivity(rows)))
