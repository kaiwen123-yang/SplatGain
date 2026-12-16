"""Self-contained numeric viewer. No sensor media or private paths are embedded."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import product
import json
import math

from experiments.v3b_report import read
from experiments.v3b_summary import METRICS,SCENES


def collect(root):
    data={}
    sources=[('factorial/means.csv',None),('coupled/quality.csv','seed'),('macro.csv','seed')]
    for filename,only in sources:
        for r in read(root/filename):
            method=r.get('method',r.get('arm'))
            if only and method!=only:
                continue
            key='/'.join([r.get('scene','macro'),r['clock'],r['projection']])
            block=data.setdefault(key,{})
            if method in block:
                raise ValueError('duplicate method')
            block[method]={k:float(r[k]) for k in METRICS}
            if not all(math.isfinite(x) for x in block[method].values()):
                raise ValueError('missing metric')
    keys={'/'.join(row) for row in product(('macro',*SCENES),('prefix','final'),('original','bounded'))}
    if set(data)!=keys or any(set(v)!={'seed','geo','plain','mlp'} for v in data.values()):
        raise ValueError('incomplete exposure')
    return data


PAGE="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SplatGain · 四段真实 RGB-D 建图对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f5;color:#142f3a;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:32px 4%}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(24px,4vw,38px);line-height:1.3}
h2{font-size:18px}.brand{font-weight:700;letter-spacing:2px;color:#10645e;font-size:13px}header{margin:14px 0 24px}label{display:flex;flex-direction:column;gap:4px;font-weight:600}
form{display:flex;flex-wrap:wrap;gap:16px;margin:18px 0}select{font:inherit;color:inherit;background:white;border:1px solid #a9bcc4;border-radius:8px;padding:8px 28px 8px 12px}
#lead{background:#103643;color:white;padding:18px 22px;border-radius:12px;margin-bottom:16px;font-size:18px}
#cards{display:grid;grid-template-columns:1fr 1fr;gap:16px}article,section{border:1px solid #dce5e6;background:white;border-radius:12px;padding:20px}
.row{display:grid;grid-template-columns:125px 1fr 72px;align-items:center;gap:10px;margin:10px 0;font-size:15px}
.row b{text-align:right}.track{background:#edf2f4;height:12px;border-radius:3px}.bar{height:100%;background:#87a6b5;border-radius:3px}
.geo{color:#00746b;font-weight:700}.geo .bar{background:#00847b}.seed .bar{background:#344f64}small,footer{color:#49616d;font-size:14px}
section{margin:16px 0;overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}td,th{padding:7px 10px;border-bottom:1px solid #e5ebed;text-align:right}
td:first-child,th:first-child{text-align:left}footer{padding-bottom:16px}strong{color:#9df6d4}
@media(max-width:780px){#cards{grid-template-columns:1fr}.row{grid-template-columns:115px 1fr 64px;font-size:14px}main{padding:20px 12px}article{padding:16px}form{gap:9px}label{font-size:14px}select{padding-right:8px}}
</style>
<main><p class="brand">SPLATGAIN　/　V3　　2026.12.16</p>
<header><h1>四段真实 RGB-D 建图对照</h1>
<p>同一套跟踪与改锚程序。普通融合独立跑一次，三个学习模型各跑三个种子。各序列等权。</p></header>
<form id="controls">
<label>场景<select id="scene"><option value="macro">四段平均</option><option value="1_desk">fr1/desk</option><option value="1_desk2">fr1/desk2</option><option value="1_xyz">fr1/xyz</option><option value="1_room">fr1/room</option></select></label>
<label>看哪张地图<select id="clock"><option value="final">结束后的地图</option><option value="prefix">查询前已建的地图</option></select></label>
<label>投影方式<select id="proj"><option value="bounded">限幅</option><option value="original">原始</option></select></label>
<label>几何模型和谁比<select id="ref"><option value="seed">普通融合</option><option value="mlp">MLP</option><option value="plain">普通 Transformer</option></select></label>
</form><div id="lead" role="status"></div><div id="cards"></div>
<section><h2>其它指标</h2><table id="more"></table></section>
<footer><p>每根条从零开始，同一张卡片共用刻度。阈值正确率和漏面都按相机实测有效深度计数。精度比较允许各次更新完成，未强制实时交付。所有数据均为同一办公环境的开发结果。</p>
<p>原始投影保留画外高斯的原始足迹。限幅仅限制协方差计算中的视角比例。切换时地图和相机保持不变。更换模型则可能同时影响地图和下一次跟踪。</p>
<p>数字来自本仓库 results/v3b/system 中的 factorial/means.csv、coupled/quality.csv 和 macro.csv。本页可离线使用。</p></footer></main>
<script>
const data=__DATA__;
const ids=['seed','plain','mlp','geo'];
const label={seed:'普通融合',plain:'普通 Transformer',mlp:'MLP',geo:'几何 Transformer'};
const get=id=>document.getElementById(id);
const cards=[['hit_l1_cm','命中深度平均误差 ↓','cm','只看相机与地图都有深度的像素。'],
['ok2_pct','2 厘米内正确率 ↑','%','每 100 个有实测深度的像素，有多少足够准。'],
['miss_pct','地图漏面 ↓','%','相机测到了，地图没有给出深度。'],
['l1_miss1m_cm','计入漏面的平均误差 ↓','cm','每个漏面按 1 米误差记入，作为额外诊断。']];
function draw(){
 const d=data[['scene','clock','proj'].map(k=>get(k).value).join('/')],ref=get('ref').value;
 const delta=(key,plus,minus,scale,unit)=>{
  const n=(d.geo[key]-d[ref][key])*scale;
  return Math.abs(n)<.005?'相差小于 0.005 '+unit:(n>0?plus:minus)+' '+Math.abs(n).toFixed(2)+' '+unit;
 };
 get('lead').innerHTML='与'+label[ref]+'相比，几何 Transformer 的平均深度误差<strong>'+delta('hit_l1_cm','增加','减少',10,'毫米')+'</strong>，2 厘米正确率<strong>'+delta('ok2_pct','提高','下降',1,'个百分点')+'</strong>。';
 get('cards').innerHTML=cards.map(([k,title,unit,note])=>{
  const top=Math.max(...ids.map(id=>d[id][k]),.0001);
  return '<article><h2>'+title+'　'+unit+'</h2>'+ids.map(id=>'<div class="row '+id+'"><span>'+label[id]+'</span><div class="track"><div class="bar" style="width:'+(100*d[id][k]/top)+'%"></div></div><b>'+d[id][k].toFixed(3)+'</b></div>').join('')+'<small>'+note+'</small></article>';
 }).join('');
 get('more').innerHTML='<thead><tr><th>方法</th><th>5 cm ↑ %</th><th>10 cm ↑ %</th><th>过近 ↓ %</th><th>过远 ↓ %</th><th>边缘 2 cm ↑ %</th><th>PSNR ↑ dB</th><th>SSIM ↑</th></tr></thead><tbody>'+ids.map(id=>'<tr class="'+id+'"><td>'+label[id]+'</td>'+['ok5_pct','ok10_pct','near_pct','far_pct','edge2_pct','psnr_db','ssim'].map(k=>'<td>'+d[id][k].toFixed(3)+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
get('controls').addEventListener('change',draw);
draw();
</script></html>
"""


def render(root):
    return PAGE.replace('__DATA__',json.dumps(collect(root),sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/v3b/system'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        f.write(render(a.source))
