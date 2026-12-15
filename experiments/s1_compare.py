"""Local-only comparison of frozen S1 and GOFusion DN maps. Never publish the HTML."""
import argparse
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s0_score import RGB, camera, file_hash, read_ply, to_field
from experiments.s1_hires import CLIPS, KEYS, Sequence, Tiled, evaluate, load_field
from splatgain.decision import _states

NAMES = ("全格点 · 48", "全格点 · 3072", "步长 4 · 3072", "GOFusion · DN")
COLORS = ("e76e42", "219d88", "5565d0", "233545", "e3e7e9")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def url(img, fmt, **params):
    buffer = BytesIO()
    img.save(buffer, format=fmt, **params)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buffer.getvalue()).decode()


def photo(rgb):
    img = Image.fromarray(np.rint(np.clip(rgb, 0., 1.) * 255).astype(np.uint8))
    img.thumbnail((480, 360), Image.Resampling.LANCZOS)
    return url(img, "JPEG", quality=86)


def error_mask(z, q, cm, counts):
    ref = q.depth.astype(float)
    valid = np.isfinite(ref) & (ref > 0)
    label = np.full(q.size, 4, np.uint8)
    label[valid] = _states(z[valid].astype(float), ref[valid], cm/100)
    if np.bincount(label[valid], minlength=4).tolist() != counts:
        raise AssertionError("Error mask does not reproduce reference counts")
    img = Image.fromarray(label, mode="P")
    img.putpalette(bytes.fromhex("".join(COLORS)))
    return url(img, "PNG", bits=4, optimize=True)


def snapshot(folder, record, name, ref):
    d = folder / name
    meta = load(d/"record.json")
    if (meta["inputs"] != ref["inputs"] or meta["factor"] != ref["factor"] or
            meta["manifest"] != ref["manifest"] or meta["state"] != record["state"]):
        raise ValueError("Map inputs or snapshot changed")
    with np.load(d/"final.npz", allow_pickle=False) as data:
        return load_field(None, {k: data[k] for k in KEYS}, record["events"][-1], None)


def compare(args):
    cv2.setNumThreads(1)
    scores = ROOT / "results"
    hires = load(scores/"s1/hires.json")["clips"]
    density = load(scores/"s1/density.json")["clips"]
    grid = load(scores/"s1/lattice/fixed3072.json")["clips"]
    ext = load(scores/"s0/geometry.json")["clips"]
    rgb = load(scores/"s0/rgb.json")
    if file_hash(args.bridge) != rgb["bridge_sha"]:
        raise ValueError("Incompatible RGB bridge")
    bridge, internal, external = RGB(args.bridge), Tiled("cuda"), Tiled("cpu")
    output = {}
    for scene, directory in CLIPS.items():
        seq = Sequence(args.work / directory / "sequence.json", 1)
        ref = hires[scene]
        source = args.runs / scene
        receipt = load(source/"receipt.json")
        if (receipt != ext[scene]["receipt"] or receipt != rgb["clips"][scene]["receipt"]
                or receipt["inputs"] != ref["inputs"] or seq.sha != receipt["manifest"]
                or ref["factor"] != receipt["factor"] or receipt["shape"] != [480, 640]):
            raise ValueError("Inconsistent source, camera or grid")
        dn = receipt["trials"]["dn"]
        ply, = list((source / "dn/gs/merged").glob("iteration_*/point_cloud.ply"))
        if file_hash(ply) != dn["ply"]:
            raise ValueError("Unexpected external PLY")
        raw = read_ply(ply)
        bridge.load(raw)
        maps = [("hires01", ref), ("density01/3072", density[scene]["budgets"]["3072"]),
                ("lattice01/fixed3072", grid[scene])]
        fields = [snapshot(args.work/"s1"/folder, record, scene, ref) for folder,record in maps]
        fields.append(to_field(raw))
        queries = seq.scoring()
        report = output[scene] = dict(input=len(seq.maps),
            integrated=int(dn["external"]["save_iteration_frames"]), views=[])
        for i in (0, len(queries)//2, len(queries)-1):
            q = queries[i]
            pose = camera(q, np.array(ref["origin"]), ref["factor"])
            item = dict(query=q.uid, seconds=q.time - seq.maps[0]["timestamp"],
                        reference=photo(q.rgb), methods=[])
            for k, field in enumerate(fields):
                im, _, stats = (external if k==3 else internal)(field, q.K, pose, q.size)
                row, depth = evaluate(q, im, stats, len(field["ids"]))
                if k < 3:
                    expected = maps[k][1]["final"]["views"][i]
                    if (expected["query_hash"] != q.fingerprint or expected["counts"] != row["counts"]
                            or abs(expected["sse"]-row["sse"]) > 1.e-7):
                        raise AssertionError("S1 rerender changed")
                    color, mse = im[..., :3], row["sse"]/q.rgb.size
                else:
                    expected = ext[scene]["methods"]["dn"]["views"][i]
                    measured = rgb["clips"][scene]["methods"]["dn"]["views"][i]
                    color = bridge.render(q, pose)/255.
                    mse = float(np.mean((color-q.rgb)**2))
                    if (measured["uid"] != q.uid or expected["uid"] != q.uid or
                            expected["counts"] != row["counts"] or abs(measured["mse"]-mse) > 1.e-8):
                        raise AssertionError("GOFusion rerender changed")
                masks = {s:error_mask(depth, q, int(s), count) for s,count in row["counts"].items()}
                item["methods"].append(dict(name=NAMES[k], psnr=-10*math.log10(mse),
                    points=len(field["ids"]), rgb=photo(color), masks=masks, counts=row["counts"]))
            report["views"].append(item)
            print(scene, q.uid, [round(m["psnr"], 3) for m in item["methods"]], flush=True)
    return output


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>SplatGain · 同视角建图对比</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;background:#eef3f4;color:#153443}
header{background:#103643;color:white;border-bottom:4px solid #14a88d;padding:16px 0}
main,header>div{width:min(1520px,96%);margin:auto}h1,h2,p{margin:0}h1{font-size:clamp(21px,2.3vw,29px)}
header small{color:#a7ecdb;font-weight:bold;letter-spacing:1px}h2{font-size:16px}
.row,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}nav{justify-content:space-between;padding:13px 0}
button,select{font:inherit;border:1px solid #b2c5ca;color:inherit;background:white;border-radius:7px;padding:6px 11px;cursor:pointer}
button[aria-pressed=true]{background:#0b7065;color:white;border-color:#0b7065}
button:hover{border-color:#0b7065}.box,section{padding:12px;background:#fff;border:1px solid #d4e0e4;border-radius:11px}
#grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:10px 0}
.tile{background:#fff;border:1px solid #d1dde3;border-radius:10px;overflow:hidden;min-width:0}
.tile h2,.tile p,.note{padding:9px 11px}.tile p,small,.note,footer{font-size:13px;color:#4b6470}
.tile h2{white-space:nowrap}.tile h2 small{float:right;font-size:12px}
.picture{display:block;border:0;border-radius:0;padding:0;width:100%;cursor:zoom-in}
img{display:block;width:100%;height:auto;aspect-ratio:4/3}
.notice{margin:0 0 10px;background:#e0efeb;border-left:4px solid #15836a;padding:8px 12px}
.warn{background:#fff0dd;color:#85440b;border-color:#e48633}
.legend{justify-content:space-between}i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #dee7ea;padding:6px}
td:first-child,th:first-child{text-align:left}th{color:#537080;font-weight:500}
.wide{overflow:auto}.t{color:#007865;font-weight:700}footer{padding:12px 0 22px}
dialog{width:min(920px,95vw);padding:12px;border:0;border-radius:10px}dialog::backdrop{background:#041d2cbd}
dialog img{max-height:80vh;object-fit:contain}dialog .row{justify-content:space-between;margin-bottom:8px}
@media(max-width:1200px){#grid{grid-template-columns:repeat(4,minmax(0,1fr))}.ref{grid-column:1/-1;display:grid;grid-template-columns:200px 1fr}.ref .picture{grid-row:1/5}.ref h2{grid-column:2}.tile h2 small{display:none}}
@media(max-width:800px){#grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}.tile h2{font-size:13px}.ref{display:block}.ref .picture{max-width:340px;margin:auto}.tile p,.tile h2,.note{padding:6px;font-size:12px}button,select{padding:5px 8px;font-size:13px}}
</style></head><body><header><div><small>SPLATGAIN　/　给定位姿 · 冻结终态 · 640 × 480</small>
<h1>同一张留出画面，四种地图重建得怎样？</h1></div></header>
<main><nav><div id="scenes" class="row"></div><div id="views" class="row"></div>
<label>深度容差　<select id="cm"><option value="10">10 cm</option><option value="5">5 cm</option></select></label></nav>
<p id="notice" class="notice"></p>
<div class="row legend"><strong id="id"></strong><span id="legend" class="row"></span></div>
<div id="grid"></div>
<section class="wide"><table><thead><tr><th>当前视角</th><th>终态点数</th><th>PSNR / dB</th><th>命中率</th><th>正确率</th><th>正确</th><th>过近</th><th>过远</th><th>未命中</th></tr></thead><tbody id="stats"></tbody></table></section>
<footer>从每段全部查询中取第一张、中间靠后一张和最后一张。统计用全分辨率，RGB 预览经过 JPEG 压缩，点击可放大。颜色按各自渲染器评分，GOFusion DN 启用深度与法向监督。几何统一按累计不透明度首次达到 0.5 的深度判定。缺失计错，参考无效处不计分。VisTa3D 采用相对平移 ×0.256 的工作假设。开发片段，未做同开销或板端比较。本页含数据缩略图，仅供本地查看。</footer>
</main><dialog id="zoom"><div class="row"><strong id="caption"></strong><button id="close">关闭</button></div><img id="detail" alt=""></dialog>
<script>
const data=__DATA__,colors=__COLORS__,names={bonn:'Bonn 推车',vista:'桌面',vista_new:'走廊',vista_b3:'厨房'},$=id=>document.getElementById(id);
let scene='vista',idx=1;
const fmt=n=>n.toLocaleString('en-US'),pct=(x,y)=>(100*x/y).toFixed(2)+'%';
function picture(url,label){
 const button=document.createElement('button');button.className='picture';const img=new Image();img.src=url;img.alt=label;button.append(img);
 button.onclick=()=>{$('caption').textContent=label;$('detail').src=url;$('detail').alt=label;$('zoom').showModal()};return button;
}
function tile(name){
 const box=document.createElement('div');box.className='tile';const h=document.createElement('h2');h.textContent=name;box.append(h);$('grid').append(box);return box;
}
function note(box,txt){const p=document.createElement('p');p.textContent=txt;box.append(p)}
function show(){
 const s=data[scene],view=s.views[idx],cm=$('cm').value,warning=s.input!==s.integrated;
 const n=view.methods[0].counts[cm].reduce((a,b)=>a+b);
 $('id').textContent=names[scene]+' · 查询 '+view.query+' · '+view.seconds.toFixed(3)+' s';
 $('notice').className='notice'+(warning?' warn':'');
 $('notice').textContent='S1 使用 '+s.input+' 张建图帧。GOFusion DN 实际积分 '+s.integrated+' / '+s.input+' 张。'+(warning?'关闭时丢弃一张深度输入，本段仅作诊断。':'输入帧数与积分数相同。')+' 下方展示全片结束后对该视角的重渲染。';
 for(const b of $('scenes').children)b.setAttribute('aria-pressed',String(b.dataset.key===scene));
 for(const [i,b] of Array.from($('views').children).entries()){b.textContent=['首张','中间','末张'][i]+' '+s.views[i].query;b.setAttribute('aria-pressed',String(i===idx))}
 $('grid').replaceChildren();$('stats').replaceChildren();
 const ref=tile('留出 RGB 原图');ref.classList.add('ref');ref.append(picture(view.reference,'原图 · '+view.query));
 note(ref,'当前查询的有效参考射线共 '+fmt(n)+' 条。');
 note(ref,'每列上图是地图渲染，下图是逐像素几何判断。正确率按全部有效射线计算，命中率表示有深度输出的比例。');
 note(ref,'S1 名称中的数字是后续每帧新增点数上限，步长 4 表示稀疏采样。');
 for(const m of view.methods){
  const [near,ok,far,miss]=m.counts[cm],psnr=m.psnr.toFixed(2),ratio=pct(ok,n),box=tile(m.name);
  box.append(picture(m.rgb,m.name+' · RGB · '+view.query));note(box,'PSNR　'+psnr+' dB');
  box.append(picture(m.masks[cm],m.name+' · '+cm+' cm · '+view.query));note(box,'正确率 '+ratio+'　漏面 '+pct(miss,n));
  const tr=document.createElement('tr');
  for(const [j,v] of [m.name,fmt(m.points),psnr,pct(n-miss,n),ratio,fmt(ok),fmt(near),fmt(far),fmt(miss)].entries()){
   const td=document.createElement('td');td.textContent=v;if(j===4)td.className='t';tr.append(td);
  }$('stats').append(tr);
 }
}
for(const [k,name] of Object.entries(names)){const b=document.createElement('button');b.dataset.key=k;b.textContent=name;b.onclick=()=>{scene=k;show()};$('scenes').append(b)}
for(let j=0;j<3;j++){const b=document.createElement('button');b.onclick=()=>{idx=j;show()};$('views').append(b)}
for(const [j,name] of ['过近','正确','过远','未命中','参考无效'].entries()){
 const el=document.createElement('span'),mark=document.createElement('i');mark.style.background='#'+colors[j];el.append(mark,name);$('legend').append(el)
}
$('close').onclick=()=>$('zoom').close();$('cm').onchange=show;show();
</script></body></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT/"work/s1/compare_local.html")
    args = p.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to((ROOT/"work").resolve()):
        p.error("Use a fresh local file in the ignored work directory")
    payload = json.dumps(compare(args), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = PAGE.replace("__COLORS__", json.dumps(COLORS)).replace("__DATA__", payload.replace("<", "\\u003c"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as out:
        out.write(html)
