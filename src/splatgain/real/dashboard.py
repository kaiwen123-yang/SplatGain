"""Generate a self-contained, offline viewer for paired event metrics."""
import argparse
import gzip
import json
import math
from pathlib import Path


def _number(x):
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x):
        raise ValueError("Expected a finite number or null")
    return x


def _region(row):
    """Retain sufficient statistics, never image data, config paths or execution logs."""
    matrix = row["transitions"]
    if len(matrix) != 4 or any(len(line) != 4 for line in matrix):
        raise ValueError("Expected a 4x4 paired transition matrix")
    counts = [n for line in matrix for n in line]
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) != row["valid_depth"]:
        raise ValueError("Depth denominator does not match nonnegative integer transitions")
    pixels = row["pixels"]
    if type(pixels) is not int or pixels < sum(counts):
        raise ValueError("Invalid regional pixel count")
    errors = [_number(row[b]["rgb_sse"]) for b in ("old", "new")]
    if any(v is None or v < 0 for v in errors):
        raise ValueError("Expected nonnegative RGB error sums")
    return dict(m=counts, p=pixels, se=errors, available=int(row["available_views"]))


def _scene(data):
    events, seen, checks = [], set(), {}
    for event in data.get("events", []):
        idx = event["index"]
        if type(idx) is not int or idx < 0 or idx in seen:
            raise ValueError("Expected distinct nonnegative event indices")
        seen.add(idx)
        scores = {}
        for key, levels in event.get("scores", {}).items():
            for threshold, report in levels.items():
                if not report:
                    continue
                if report["state_order"] != ["near", "correct", "far", "miss"]:
                    raise ValueError("Unexpected depth state ordering")
                if checks.setdefault((key, threshold), report["settings"]) != report["settings"]:
                    raise ValueError("Inconsistent metric settings within a series")
                scores.setdefault(key, {})[threshold] = {
                    "views": int(report["views"]),
                    "regions": {r: _region(v) for r, v in report["regions"].items()},
                }
        nodes = ("timestamp", "points_before", "points_after", "n_base",
                 "n_extra", "lookahead", "map_ms")
        events.append(dict(index=idx, frame=str(event.get("frame_id", idx)), scores=scores,
                           **{k: _number(event.get(k)) for k in nodes}))
    return dict(name=str(data.get("name", "未命名场景")), ref=str(data.get("reference_kind", "")),
                queries=len(set(data.get("query_ids", []))),
                events=sorted(events, key=lambda x: x["index"]))


def build_html(datasets, *, linked_pixels=False):
    """Embed a compact allow-list of JSON fields, safe against closing-script tags."""
    blob = json.dumps([_scene(d) for d in datasets], ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))
    blob = blob.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _PAGE.replace("__SCENES__", blob).replace("__LINKED__", "true" if linked_pixels else "false")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {p.resolve() for p in args.inputs}:
        parser.error("Refusing to overwrite an input file")
    data = [json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz"
                       else p.read_bytes()) for p in args.inputs]
    html = build_html(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote {len(data)} scenes, {sum(len(d.get('events', [])) for d in data)} events")


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>SplatGain · 高斯地图更新评测</title>
<style>
:root{--ink:#172f3d;--line:#d9e2e4;--muted:#536a75;--up:#007461;--down:#b2422d;--blue:#2851b6}
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1380px;margin:auto;padding:28px clamp(12px,3vw,42px) 50px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{border-bottom:2px solid var(--ink);padding-bottom:17px}
.brand{font-weight:750;letter-spacing:.12em;color:var(--up);font-size:13px}
h1,h2,p{margin:0}h1{font-size:clamp(23px,3vw,33px);letter-spacing:.01em}h2{font-size:17px}
small,.hint,footer{font-size:13px;color:var(--muted)}.hint{margin-top:7px}
label{display:grid;gap:4px;font-size:13px;color:var(--muted)}
select,button{font:inherit;font-size:14px;color:var(--ink);background:white;min-height:36px;max-width:100%;min-width:0;padding:6px 10px;border-radius:6px;border:1px solid #bfcdd2;cursor:pointer}
button:hover,button[aria-pressed=true]{color:var(--blue);border-color:var(--blue);background:#eff4ff}
:focus-visible{outline:3px solid #437ad4;outline-offset:2px}
.filters,.totals,.panels{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.filters{grid-template-columns:1.2fr 1.35fr 1fr .62fr;padding:18px 0 12px}.filters>*{min-width:0}
.notice{padding:10px 14px;background:#e3ecee;margin:0 0 16px;border-left:3px solid #557681;font-size:13px}
section,article{background:white;border:1px solid var(--line);border-radius:10px;min-width:0;padding:17px}
article strong{display:block;font-size:clamp(21px,2.3vw,30px);font-weight:650;line-height:1.5;overflow-wrap:anywhere}
.pos{color:var(--up)}.neg{color:var(--down)}.panels{grid-template-columns:1.35fr 1fr;margin-top:14px}
.details{margin-top:14px}.scroll{overflow:auto;max-height:355px}
table{font-size:13px;border-collapse:separate;border-spacing:0;text-align:right;width:100%;white-space:nowrap}
th,td{padding:9px;border-bottom:1px solid #e9eeef}th{font-weight:550;background:#f3f7f8;color:#38515d}
thead th{position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tbody tr[aria-selected=true] td{background:#e6f0ff}tbody tr[data-pick]{cursor:pointer}tbody tr[data-pick]:hover td{background:#edf5f7}
td button{min-height:26px;font-size:13px;padding:2px 7px}
#matrix{border-spacing:3px;margin-top:8px}#matrix td,#matrix th{text-align:center;border-radius:4px;padding:9px 6px;border:0}
#matrix td{font-weight:600}.action{display:flex;gap:4px;flex-wrap:wrap}
.summary{margin:12px 0;padding:11px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
#chart svg{display:block;width:100%;min-width:440px;cursor:pointer}
#chart{overflow:auto}#chart text{fill:var(--muted);font:12px system-ui}
input[type=range]{width:100%;accent-color:var(--blue);cursor:pointer}
.legend{display:flex;gap:16px;font-size:13px;flex-wrap:wrap;margin-top:10px}
footer{padding:18px 0 0}footer p{margin-top:6px}
[hidden]{display:none!important}
@media(max-width:950px){.panels{grid-template-columns:1fr}.filters,.totals{grid-template-columns:1fr 1fr}}
@media(max-width:520px){section,article{padding:12px}.filters,.totals,.panels{gap:8px}.filters label{display:block}select{width:100%}.filters select{margin-top:4px}body{font-size:14px}.row{align-items:flex-start}}
@media print{main{padding:0}.scroll{max-height:none;overflow:visible}.action,input[type=range]{display:none}section,article{break-inside:avoid}}
</style></head>
<body><main><header><div><div class="brand">SPLATGAIN</div><h1>高斯地图更新评测</h1></div>
<div id="source" class="hint"></div></header>
<div class="filters">
<label>场景<select id="scene"></select></label>
<label>对照分支<select id="branch"></select></label>
<label>评测区域<select id="roi"></select></label>
<label>正确深度容差<select id="tol"></select></label>
</div>
<label style="display:flex;gap:6px;align-items:center;margin-top:10px"><input type="checkbox" id="active" checked>在即时增密、同等优化和后续窗口中只统计确实新增可选点的事件</label>
<p class="notice" id="notice"></p>
<noscript>请在允许 JavaScript 的浏览器中离线打开本文件。</noscript>
<section id="empty" hidden>此选择下没有已评测事件。缺失分支不按零收益计入。</section>
<div id="content">
<div class="row"><h2>所选事件合计</h2><small id="sample"></small></div>
<div id="totals" class="totals" style="margin-top:9px"></div>
<div class="panels">
<section><div class="row"><h2>净变化趋势</h2><small>单位为百分点</small></div>
<div class="legend"><span class="pos">▮ 单次净补回</span><span class="neg">▮ 单次净破坏</span><span style="color:var(--blue)">━ 累计净变化</span></div>
<div id="chart"></div>
<input id="slider" type="range" min="0" step="1" aria-label="按评测顺序选择事件">
<div id="selected" class="summary" aria-live="polite"></div>
<a id="inspect" hidden target="_blank" rel="noopener" style="color:#006356;font-weight:700"></a>
<p class="hint">横轴按已评测事件排列。点击图表、拖动滑块或在下表中选择事件。累计值按截至该事件的有效深度射线数加权。</p>
</section>
<section><div class="row"><h2>深度状态转移</h2>
<div class="action"><button id="single">当前事件</button><button id="pooled">全部合计</button></div></div>
<p id="scope" class="hint"></p>
<div class="scroll"><table id="matrix" aria-label="行是对照支，列是比较支"></table></div>
<div class="legend"><span class="pos">● 补回到正确</span><span class="neg">● 原正确被破坏</span></div>
<p class="hint" id="conditional"></p></section></div>
<section class="details"><div class="row"><h2>逐事件记录</h2><small>事件编号从 0 开始，按原始顺序排列</small></div>
<div class="scroll" style="margin-top:10px"><table id="events"></table></div></section>
<section class="details"><div class="row"><h2>区域汇总</h2><small>各区域相互重叠，请勿相加</small></div>
<div class="scroll" style="margin-top:10px"><table id="groups"></table></div></section>
</div>
<footer><p>正确覆盖、补回与破坏均以有效参考深度为分母。未命中参与计分，缺参考不计分。净变化等于补回率减破坏率。</p>
<p>PSNR 由区域内 RGB 三通道的累计平方误差和像素数重算，变化量为比较支减对照支。缺数据或任一分支的 PSNR 为无穷时显示「—」。</p>
<p>同一批查询视角可能被多次使用。累计值概括已评测分支相对于各自对照的差异，不能解释为最终地图相对起始地图的增幅。事件、视角和像素均可能相关。</p></footer>
</main><script id="data" type="application/json">__SCENES__</script>
<script>
'use strict';
const scenes=JSON.parse(document.getElementById('data').textContent);
const el=id=>document.getElementById(id);
const labels={paired:'有无增密 · 同等优化',future:'有无增密 · 后续窗口',update:'完整事件前后',base:'仅拓图',insert:'即时增密',refine:'写入后连续优化'};
const rois={full:'全图',object:'物体',ring:'物体外邻环',edge:'深度边界',non_edge:'有效非边界'};
const states=['过近','正确','过远','未命中'];
const num=x=>x==null?'—':x.toLocaleString('zh-CN');
const fmt=(v,k=3)=>v==null?'—':v.toFixed(k);
const pct=v=>v==null?'—':fmt(v*100)+'%';
const signed=(x,k=3)=>x==null?'—':(x>0?'+':'')+(x!==0&&Math.abs(x)<0.001?x.toExponential(2):fmt(x,k));
const tone=v=>v==null?'':v>0?'pos':v<0?'neg':'';
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
let series=[],pick=0,total=null,combined=false;
const scene=()=>scenes[Number(el('scene').value)];
function options(id,items,preferred){
  const box=el(id);
  box.replaceChildren(...items.map(([value,text])=>new Option(text,value)));
  box.disabled=!items.length;
  if(items.some(([key])=>key===preferred))box.value=preferred;
}
function reset(){
  const events=scene()?.events||[];
  const keys=new Set(events.flatMap(e=>Object.keys(e.scores)));
  const branches=[...Object.keys(labels).filter(k=>keys.has(k)),...[...keys].filter(k=>!Object.hasOwn(labels,k))];
  options('branch',branches.map(k=>[k,labels[k]||(k.startsWith('step_')?'连续优化 · 第 '+k.slice(5)+' 步':k)]),el('branch').value||'paired');
  resetLevels();
}
function resetLevels(){
  const events=scene()?.events||[];
  const keys=[...new Set(events.flatMap(e=>Object.keys(e.scores[el('branch').value]||{})))];
  options('tol',keys.map(k=>[k,k]),el('tol').value||'10cm');
  refresh();
}
function collect(roi){
  const list=[];
  for(const event of scene().events){
    if(el('active').checked && ['paired','future','insert'].includes(el('branch').value) && event.n_extra===0) continue;
    const report=event.scores[el('branch').value]?.[el('tol').value];
    if(!report)continue;
    const region=report.regions[roi];
    if(region)list.push({...region,event,views:report.views});
  }
  return list;
}
function pooled(rows){
  const out={m:Array(16).fill(0),p:0,se:[0,0],views:0,available:0};
  for(const row of rows){
    out.p+=row.p;out.views+=row.views;out.available+=row.available;
    row.m.forEach((x,i)=>out.m[i]+=x);
    row.se.forEach((x,i)=>out.se[i]+=x);
  }
  return out;
}
function metrics(row){
  const m=row.m, n=m.reduce((x,y)=>x+y,0);
  const gain=m[1]+m[9]+m[13],harm=m[4]+m[6]+m[7];
  const old=harm+m[5],updated=gain+m[5];
  const db=row.se.map(s=>row.p&&s>0?-10*Math.log10(s/(3*row.p)):null);
  const delta=db.includes(null)?null:db[1]-db[0];
  return {n,gain,harm,old,updated,delta,net:n?100*(gain-harm)/n:null,db};
}
const ratio=(a,n)=>n?a/n:null;
function card(title,value,caption,cls=''){
  return '<article><small>'+title+'</small><strong class="'+cls+'">'+value+'</strong><small>'+caption+'</small></article>';
}
function refresh(){
  const s=scene(),b=el('branch').value;
  const last=series[pick]?.event.index;
  series=s?collect(el('roi').value):[];
  pick=Math.max(0,series.findIndex(r=>r.event.index===(last??4)));
  el('content').hidden=!series.length; el('empty').hidden=!!series.length;
  el('source').textContent=s?[s.ref,'查询视角 ID 共 '+s.queries+' 个'].filter(Boolean).join(' · '):'无数据';
  const notes={future:'比较固定后续动作后的两支。后续窗口不足的事件不纳入。',paired:'同一地图分叉，两支进行同等优化，只有比较支增密。',update:'比较整个事件前后，多项操作可能共同起作用。',base:'只看拓图阶段前后。',insert:'只看增密写入的即时影响。',refine:'只看写入后连续优化的影响。'};
  el('notice').textContent=(notes[b]||'')+' 相同查询视角反复参与评测，累计射线数不能作为独立样本量。';
  if(!series.length)return;
  total=pooled(series);
  const t=metrics(total);
  const supported=series.filter(r=>metrics(r).n>0).length;
  el('sample').textContent='有结果 '+series.length+' / '+s.events.length+' 个事件 · 有深度参考 '+supported+' 个 · 有效射线 '+num(t.n)+' 条';
  const missing=total.available===0?'未提供物体掩码':total.p?'没有有效深度参考':'区域为空';
  el('totals').innerHTML=
    card('补回率',pct(ratio(t.gain,t.n)),t.n?num(t.gain)+' 条由错变对':missing,'pos')+
    card('破坏率',pct(ratio(t.harm,t.n)),t.n?num(t.harm)+' 条由对变错':missing,'neg')+
    card('净变化 · 百分点',signed(t.net),t.n?pct(t.old/t.n)+' → '+pct(t.updated/t.n):missing,tone(t.net))+
    card('PSNR 变化 · dB',signed(t.delta),num(total.p)+' 个 RGB 像素',tone(t.delta));
  el('slider').max=series.length-1;
  const header=cols=>'<thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead>';
  const values=t=>[num(t.n),t.n?num(t.gain):'—',t.n?num(t.harm):'—',pct(ratio(t.old,t.n)),pct(ratio(t.updated,t.n)),
      '<b class="'+tone(t.net)+'">'+signed(t.net)+'</b>',signed(t.delta)];
  const cols=['参考射线','补回数','破坏数','原正确率','新正确率','净变化 pp','ΔPSNR dB'];
  const cells=vals=>vals.map(x=>'<td>'+x+'</td>').join('');
  el('events').innerHTML=header(['事件','帧 ID','增密数',...cols])+
    '<tbody>'+series.map((r,i)=>'<tr data-pick="'+i+'">'+cells(['<button>#'+r.event.index+'</button>',esc(r.event.frame),num(r.event.n_extra),...values(metrics(r))])+'</tr>').join('')+'</tbody>';
  el('groups').innerHTML=header(['区域','有深度的事件',...cols])+'<tbody>'+
    Object.entries(rois).map(([k,v])=>{
      const rows=collect(k),t=metrics(pooled(rows));
      return '<tr>'+cells(['<button data-roi="'+k+'" aria-pressed="'+(k===el('roi').value)+'">'+v+'</button>',
        rows.filter(r=>metrics(r).n>0).length+' / '+rows.length,...values(t)])+'</tr>';
    }).join('')+'</tbody>';
  selectEvent(pick);
}
function chart(){
  const w=680,h=226,l=66,r=17,top=19,base=103;
  const step=(w-l-r)/series.length;
  let count=0,net=0,limit=0;
  const rows=series.map((row,i)=>{
    const t=metrics(row);count+=t.n;net+=t.gain-t.harm;
    const avg=t.n?100*net/count:null;
    limit=Math.max(limit,Math.abs(t.net||0),Math.abs(avg||0));
    return {x:l+(i+.5)*step,y:t.net,avg,id:row.event.index};
  });
  limit=limit>0?limit*1.12:1;
  const py=v=>base-v*(base-top)/limit;
  const title='事件净变化及累计净变化，单位为百分点';
  let svg='<svg role="img" aria-label="'+title+'" viewBox="0 0 '+w+' '+h+'">';
  svg+='<rect fill="#e8eef6" x="'+(l+pick*step)+'" y="'+top+'" width="'+step+'" height="168" rx="3"/>';
  for(const tick of [-limit,-limit/2,0,limit/2,limit]){
    const lineY=py(tick);
    const label=tick===0?'0':Math.abs(tick)<0.001?tick.toExponential(1):fmt(tick,limit>=1?2:4);
    svg+='<path d="M'+l+' '+lineY+'H'+(w-r)+'" stroke="'+(tick===0?'#738795':'#dfe7eb')+'"/>'+
      '<text x="'+(l-9)+'" y="'+(lineY+4)+'" text-anchor="end">'+label+'</text>';
  }
  let path='',move=true;
  const spacing=Math.max(1,Math.ceil(series.length/7));
  rows.forEach(({x,y,avg,id},i)=>{
    if(i%spacing===0)svg+='<text x="'+x+'" y="211" text-anchor="middle">#'+id+'</text>';
    if(y===null){move=true;return}
    const width=Math.min(26,step*.62);
    svg+='<rect x="'+(x-width/2)+'" y="'+Math.min(base,py(y))+'" width="'+width+'" height="'+Math.abs(base-py(y))+'" fill="'+(y>=0?'#008974':'#c65f47')+'"><title>#'+id+' · '+signed(y)+' pp</title></rect>';
    path+=(move?'M':'L')+x+' '+py(avg)+' ';move=false;
    if(i===pick||rows.length<=24)svg+='<circle cx="'+x+'" cy="'+py(avg)+'" r="'+(i===pick?4:2.6)+'" fill="#2851b6"/>';
  });
  svg+='<path d="'+path+'" stroke="#2851b6" stroke-width="2" stroke-linejoin="round" fill="none"/></svg>';
  el('chart').innerHTML=count?svg:'<p class="notice">没有可用于几何计分的参考射线，仍可查看已有的 RGB 指标。</p>';
  const plot=el('chart').querySelector('svg');
  if(plot)plot.onclick=e=>{
    const rect=plot.getBoundingClientRect();
    selectEvent(Math.floor(((e.clientX-rect.left)*w/rect.width-l)/step));
  };
  return rows[pick].avg;
}
function matrix(){
  const r=combined?total:series[pick],t=metrics(r);
  el('single').setAttribute('aria-pressed',String(!combined));
  el('pooled').setAttribute('aria-pressed',String(combined));
  el('scope').textContent=(combined?'当前筛选合计':'事件 #'+r.event.index)+' · 行表示对照支，列表示比较支 · 单位为射线条数';
  if(!t.n){
    el('matrix').innerHTML='';
    el('conditional').textContent=r.available?'此区域没有有效参考深度。':'此区域没有物体掩码。';
    return;
  }
  const head='<thead><tr><th>对照 ↓</th>'+states.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead>';
  const body=states.map((name,i)=>'<tr><th>'+name+'</th>'+states.map((_,j)=>{
    const n=r.m[4*i+j],gain=j===1&&i!==1,harm=i===1&&j!==1;
    const color=gain?'0,150,111':harm?'213,79,48':'54,111,152';
    const strength=.045+.27*Math.sqrt(n/t.n);
    return '<td style="background:rgba('+color+','+strength+')" title="'+name+' → '+states[j]+' · '+pct(n/t.n)+'">'+num(n)+'</td>';
  }).join('')+'</tr>').join('');
  el('matrix').innerHTML=head+'<tbody>'+body+'</tbody>';
  el('conditional').textContent='在原先正确的 '+num(t.old)+' 条射线中，'+num(t.harm)+' 条转为错误。条件破坏率为 '+pct(ratio(t.harm,t.old))+'。';
}
function selectEvent(i){
  if(!series.length)return;
  pick=Math.max(0,Math.min(series.length-1,i));
  el('slider').value=pick;
  const r=series[pick],e=r.event,t=metrics(r),avg=chart();
  const annotation=['帧 '+e.frame,e.lookahead!=null&&el('branch').value==='future'?'后续 '+e.lookahead+' 次事务':'',
    e.points_before!=null&&e.points_after!=null?'高斯数 '+num(e.points_before)+' → '+num(e.points_after):'',
    e.map_ms!=null?'建图记录 '+fmt(e.map_ms,1)+' ms':''].filter(Boolean).join(' · ');
  el('selected').innerHTML='<b>事件 #'+e.index+'</b> · 净变化 <strong class="'+tone(t.net)+'">'+signed(t.net)+
    ' pp</strong> · 累计 '+signed(avg)+' pp · ΔPSNR '+signed(t.delta)+' dB<p class="hint">'+esc(annotation)+'</p>';
  if(__LINKED__){
    const detail=el('inspect');
    detail.hidden=false;
    detail.href='pixels/'+Number(el('scene').value)+'/'+e.index+'.html';
    detail.textContent='打开事件 #'+e.index+' 逐像素对照 · 有无增密、同等优化、10 cm、全图 ↗';
  }
  el('events').querySelectorAll('tr[data-pick]').forEach(row=>{
    const active=Number(row.dataset.pick)===pick;
    row.setAttribute('aria-selected',String(active));
    row.querySelector('button').setAttribute('aria-pressed',String(active));
  });
  matrix();
}
el('scene').onchange=reset;
el('branch').onchange=resetLevels;
el('active').onchange=el('roi').onchange=el('tol').onchange=refresh;
el('slider').oninput=e=>selectEvent(Number(e.target.value));
el('events').onclick=e=>{const row=e.target.closest('[data-pick]');if(row)selectEvent(Number(row.dataset.pick))};
el('groups').onclick=e=>{const row=e.target.closest('[data-roi]');if(row){el('roi').value=row.dataset.roi;refresh()}};
el('single').onclick=()=>{combined=false;matrix()};
el('pooled').onclick=()=>{combined=true;matrix()};
options('scene',scenes.map((s,i)=>[String(i),s.name]),'0');
options('roi',Object.entries(rois),'full');
reset();
</script></body></html>"""


if __name__ == "__main__":
    main()
