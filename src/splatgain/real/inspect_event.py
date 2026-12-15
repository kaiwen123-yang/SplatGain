"""Build a private, offline pixel inspector for one archived map event."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .metrics import aggregate_views, evaluate_view
from .replay import Replay

_BRANCH = {
    "paired": ("不增密，等步优化", "增密，等步优化"),
    "update": ("整个事件之前", "整个事件之后"),
    "base": ("拓图前", "仅拓图后"),
    "insert": ("仅拓图", "立即增密"),
    "refine": ("增密后", "连续优化后"),
    "future": ("不增密，后续重放", "增密，后续重放"),
}
_PALETTE = np.array([[54, 40, 118], [34, 112, 166], [21, 167, 153],
                     [129, 206, 101], [255, 227, 104]], float)
_UNKNOWN = (62, 70, 86)
_MISS = (6, 11, 23)
_GAIN = (0, 238, 175)
_HARM = (255, 89, 70)


def _encode(raw):
    return base64.b64encode(raw).decode("ascii")


def _png(data):
    buff = BytesIO()
    Image.fromarray(np.clip(np.rint(data), 0, 255).astype(np.uint8)).save(buff, "PNG")
    return "data:image/png;base64," + _encode(buff.getvalue())


def _depth(z, prediction):
    valid = np.isfinite(z) & (z > 0)
    lut = np.linspace(0., 6., len(_PALETTE))
    out = np.stack([np.interp(np.where(valid, z, 0.), lut, col)
                    for col in _PALETTE.T], axis=-1)
    out[~valid] = _MISS if prediction else _UNKNOWN
    return out


def _mask(old, new, gt, tol):
    # Match decision.transitions exactly, including inclusive tolerance endpoints.
    old, new, gt = (np.asarray(z, dtype=float) for z in (old, new, gt))
    valid = (gt > 0) & np.isfinite(gt)
    a, b = (valid & (z >= gt - tol) & (z <= gt + tol) for z in (old, new))
    return valid, b & ~a, a & ~b


def _pack(query, a, b, tol):
    z, left, right = query.depth, a[..., 4], b[..., 4]
    report = evaluate_view(left, right, z, a[..., :3], b[..., :3], query.rgb,
                           query.mask, tol=tol)
    valid, gain, harm = _mask(left, right, z, tol)
    full = report["regions"]["full"]
    if (full["gain_count"], full["harm_count"]) != (int(gain.sum()), int(harm.sum())):
        raise RuntimeError("Overlay disagrees with the official transition counts")
    overlay = query.rgb * 145.
    overlay[~valid] = _UNKNOWN
    overlay[gain] = _GAIN
    overlay[harm] = _HARM
    # Pixel triples in little-endian float32. Unknown and missed depths are distinct.
    packed = np.stack([np.where(valid, z, 0), left, right], axis=-1).astype("<f4")
    h, w = z.shape
    item = dict(uid=str(query.uid), width=w, height=h, values=_encode(packed.tobytes()),
                rgb=[_png(255 * im) for im in (query.rgb, a[..., :3], b[..., :3])],
                depth=[_png(_depth(im, k > 0)) for k, im in enumerate((z, left, right))],
                overlay=_png(overlay), stats=full)
    return item, report


def inspect_event(sequence, archive, event, *, branch="paired", query_id=None, device="cpu", cm=10,
                  cached_replay=None, expected=None):
    if cm not in (5, 10) or (branch not in _BRANCH and not branch.startswith("step_")):
        raise ValueError("Unknown tolerance or branch")
    replay = cached_replay if cached_replay is not None else Replay(sequence, archive, device)
    if not 0 <= event < len(replay.records):
        raise ValueError("Event index out of range")
    queries = [q for q in replay.queries if query_id is None or q.uid == query_id]
    if not queries:
        raise ValueError("No matching held-out query")
    states, pairs, _ = replay.branch(event)
    if branch not in pairs:
        raise ValueError("Branch unavailable at this event. Check the remaining horizon")
    left, right = pairs[branch]
    frames, reports = [], []
    for query in queries:
        images = replay.render_view({k: states[k] for k in (left, right)}, query)
        frame, report = _pack(query, images[left], images[right], cm / 100)
        frames.append(frame)
        reports.append(report)
    data = dict(name=replay.seq.name, event=event, frame=replay.frames[event].uid,
                reference=replay.meta["reference_kind"], cm=cm,
                sides=_BRANCH.get(branch, ("本步优化前", "本步优化后")),
                branch=branch, q=replay.cfg.q, device=device,
                horizon=replay.cfg.horizon if branch == "future" else 0,
                aggregate=aggregate_views(reports)["regions"]["full"], frames=frames)
    if expected is not None and data["aggregate"] != expected:
        raise ValueError("Pixel overlay metrics differ from the event report")
    return _HTML.replace("__DATA__", json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--event", type=int, required=True)
    p.add_argument("--branch", default="paired", help="paired, future, insert, update, base, refine, step_N")
    p.add_argument("--query-id")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--cm", type=int, choices=(5, 10), default=10)
    p.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args(argv))
    dest = args.pop("output")
    if dest.suffix.lower() not in {".html", ".htm"}:
        p.error("Expected an HTML output path")
    page = inspect_event(**args)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
    print("Saved a local HTML file containing query imagery. Keep it out of version control.")


_HTML = r"""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>SplatGain · 事件逐像素复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#172d40;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:auto;padding:22px clamp(12px,3vw,40px)}
h1,h2,p,figure{margin:0}h1{font-size:27px}h2{font-size:17px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{padding-bottom:14px;border-bottom:2px solid #244158;margin-bottom:14px}
small,footer,.hint,figcaption{font-size:13px;color:#496276}small{font-weight:700;color:#087461;letter-spacing:.1em}
button,select{border-radius:6px;padding:7px 10px;font:inherit;color:inherit;background:white;border:1px solid #c0cdd1;cursor:pointer;max-width:100%}
button[aria-pressed=true]{background:#203b51;color:white;border-color:#203b51}
section,.box{padding:14px;border-radius:10px;border:1px solid #dce5e7;background:white}
section{margin-top:12px}.grid,.detail,.numbers{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}
.detail{grid-template-columns:1.35fr 1fr;margin-top:12px}.numbers{gap:6px;margin:13px 0}
.numbers div{background:#edf3f5;border-radius:8px;padding:9px;font-size:13px}
.numbers strong{display:block;font-size:clamp(16px,1.8vw,24px)}
.grid{margin-top:10px}.grid img,.box img{display:block;width:100%;cursor:crosshair;image-rendering:pixelated;border-radius:6px}
figcaption{margin-bottom:5px;font-weight:600}.box img{margin-top:9px}
.legend{display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:13px;margin-top:8px}
i{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}
#scale{background:linear-gradient(90deg,#362876,#2270a6,#15a799,#81ce65,#ffe368);width:130px;height:10px}
#tip{position:fixed;z-index:5;background:#0e263aed;color:white;padding:10px 14px;border-radius:8px;pointer-events:none;white-space:pre;font-size:13px;box-shadow:0 5px 22px #102c472f}
#pointer{padding:12px;background:#152f46;color:white;border-radius:6px;white-space:pre-line;margin-top:12px;min-height:103px}
table{font-size:14px;text-align:right;width:100%;border-collapse:collapse;margin:8px 0 14px}td,th{padding:5px 1px;border-bottom:1px solid #e5eaee}th:first-child,td:first-child{text-align:left}
footer{margin:12px 0}#info{overflow-wrap:anywhere}.toolbar{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
@media(max-width:800px){.detail{grid-template-columns:1fr}.grid{gap:6px}section,.box{padding:10px}}
@media(max-width:600px){.grid{grid-template-columns:1fr}h1{font-size:22px}}
</style></head>
<body><main>
<header><div><small>SPLATGAIN　/　像素复核</small><h1 id="title"></h1><p id="info" class="hint"></p></div>
<div class="toolbar"><label for="query">留出视角</label><button id="prev" aria-label="前一视角">‹</button><select id="query"></select><button id="next" aria-label="后一视角">›</button></div></header>
<div class="row"><b id="pair"></b><div class="toolbar"><button id="rgb">彩色</button><button id="depth">深度</button></div></div>
<section><div class="grid">
<figure><figcaption id="gtlabel">查询观测</figcaption><img id="im0" alt="查询参考"></figure>
<figure><figcaption id="before"></figcaption><img id="im1" alt="对照支渲染"></figure>
<figure><figcaption id="after"></figcaption><img id="im2" alt="比较支渲染"></figure>
</div>
<div id="key"><div class="legend"><span>0 m</span><span id="scale"></span><span>≥ 6 m</span><span><i style="background:#3e4656"></i>参考未知</span><span><i style="background:#060b17"></i>未命中</span></div></div>
</section>
<div class="detail"><div class="box"><div class="row"><h2>正确性发生变化的射线</h2><span id="shape" class="hint"></span></div>
<img id="overlay" alt="补回与破坏像素叠加在查询观测之上">
<div class="legend"><span><i style="background:#00eeaf"></i>补回</span><span><i style="background:#ff5946"></i>破坏</span><span><i style="background:#3e4656"></i>未知</span><span>暗底为其余有效射线</span></div></div>
<div class="box"><h2>当前视角</h2><div class="numbers" id="stats"></div>
<table><thead><tr><th>指标</th><th>对照支</th><th>比较支</th></tr></thead><tbody id="table"></tbody></table>
<p id="all" class="hint"></p>
<div id="pointer"></div></div></div>
<footer>所有位置均为评测网格坐标。未命中仍计入分母。参考未知仅在几何计分时排除。固定色标只裁切显示范围，读数保留原深度。不同视角下的射线可能相关。文件包含实拍图像，仅限获准用途。</footer>
</main><div id="tip" hidden></div>
<script type="application/json" id="data">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const n=x=>x.toLocaleString('zh-CN');
const fmt=(x,scale=1,suffix='')=>x==null?'—':(x*scale).toFixed(3)+suffix;
const rate=x=>fmt(x,100,'%');
const signed=x=>x>0?'+'+n(x):n(x);
const tip=$('tip'),query=$('query');
let current,raw,mode='rgb';
$('title').textContent=D.name+' · 事件 #'+D.event;
$('info').textContent='建图帧 '+D.frame+' · '+D.reference+' · '+D.device.toUpperCase()+' · 首交阈值 '+D.q;
$('pair').textContent=D.branch+' · '+D.sides.join(' → ')+(D.horizon?' · 后续 '+D.horizon+' 次':'')+' · 公差 ±'+D.cm+' cm';
$('before').textContent='对照支 · '+D.sides[0]; $('after').textContent='比较支 · '+D.sides[1];
D.frames.forEach((f,i)=>query.add(new Option((i+1)+' / '+D.frames.length+'　'+f.uid,i)));
function show(){
  $('gtlabel').textContent=mode==='rgb'?'留出查询 · 彩色观测':'留出查询 · 参考深度';
  $('key').hidden=mode!=='depth';
  for(const m of ['rgb','depth'])$(m).setAttribute('aria-pressed',String(mode===m));
  current[mode].forEach((src,i)=>$('im'+i).src=src);
}
function change(i){
  query.selectedIndex=(i+D.frames.length)%D.frames.length;
  current=D.frames[query.selectedIndex];
  raw=new DataView(Uint8Array.from(atob(current.values),c=>c.charCodeAt(0)).buffer);
  const t=current.stats;
  show();
  $('overlay').src=current.overlay;
  $('shape').textContent=current.width+' × '+current.height+' · '+n(t.valid_depth)+' 条有效射线';
  $('stats').innerHTML=[['补回',n(t.gain_count),rate(t.gain),'#007462'],['破坏',n(t.harm_count),rate(t.harm),'#b03b2b'],['净变化',signed(t.net_count),fmt(t.net,100,' pp'),'#1a466f']].map(([label,num,val,c])=>'<div>'+label+'<strong style="color:'+c+'">'+(t.valid_depth?num:'—')+'</strong>'+val+'</div>').join('');
  const lines=[['正确覆盖',v=>rate(v.correct_rate)],['未命中率',v=>rate(v.miss_rate)],['共同命中 MAE',v=>fmt(v.common_mae_m,100,' cm')],['PSNR',v=>v.rgb_exact?'∞':fmt(v.psnr_db,1,' dB')],['SSIM',v=>fmt(v.ssim)]];
  $('table').innerHTML=lines.map(([k,value])=>'<tr><td>'+k+'</td><td>'+value(t.old)+'</td><td>'+value(t.new)+'</td></tr>').join('');
  const a=D.aggregate;
  $('all').textContent='本文件 '+D.frames.length+' 个视角共 '+n(a.valid_depth)+' 条有效射线，补回 '+n(a.gain_count)+' 条，破坏 '+n(a.harm_count)+' 条，净变化 '+fmt(a.net,100,' pp')+'。';
  $('pointer').textContent='在任意图上移动指针或轻触像素，查看同一射线在参考、对照支和比较支中的深度与判定。';
  tip.hidden=true;
}
function inspect(e){
  const rect=e.currentTarget.getBoundingClientRect();
  const x=Math.min(current.width-1,Math.max(0,Math.floor((e.clientX-rect.left)*current.width/rect.width)));
  const y=Math.min(current.height-1,Math.max(0,Math.floor((e.clientY-rect.top)*current.height/rect.height)));
  const off=12*(x+y*current.width),tol=D.cm/100;
  const [z,a,b]=[0,4,8].map(k=>raw.getFloat32(off+k,true));
  const status=v=>!Number.isFinite(v)?'未命中':!z?'不计分':v<z-tol?'过近':v>z+tol?'过远':'正确';
  const label=v=>Number.isFinite(v)?v.toFixed(4)+' m　'+status(v):'未命中';
  const mark=!z?'参考未知':status(a)==='正确'?(status(b)==='正确'?'保持正确':'破坏'):(status(b)==='正确'?'补回':'仍未正确');
  const s='像素 ('+x+', '+y+')　'+mark+'\n参考　'+(z?z.toFixed(4)+' m':'未知')+'\n对照　'+label(a)+'\n比较　'+label(b);
  $('pointer').textContent=tip.textContent=s;
  tip.hidden=e.pointerType==='touch';
  tip.style.left=Math.max(4,Math.min(e.clientX+15,innerWidth-tip.offsetWidth-5))+'px';
  tip.style.top=Math.max(4,e.clientY+tip.offsetHeight+18>innerHeight?e.clientY-tip.offsetHeight-12:e.clientY+15)+'px';
}
for(const im of document.querySelectorAll('img')){
  im.onpointermove=inspect;im.onpointerdown=inspect;im.onpointerleave=()=>tip.hidden=true;
}
query.onchange=()=>change(query.selectedIndex);
$('prev').onclick=()=>change(query.selectedIndex-1);
$('next').onclick=()=>change(query.selectedIndex+1);
for(const m of ['rgb','depth'])$(m).onclick=()=>{mode=m;show()};
change(0);
</script></body></html>"""


if __name__ == "__main__":
    main()
