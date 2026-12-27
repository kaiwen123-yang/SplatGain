"""Build the working paper's tables from public scalar records and verify the selected examples."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
NUM=ROOT/"results"
BOUND={}


def file(name):
    p=NUM/name
    identity=sha256(p.read_bytes()).hexdigest()
    assert BOUND.setdefault(name,identity)==identity
    return p


def rows(name):
    with file(name+".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def one(name,**where):
    result=[q for q in rows(name) if all(q[k]==str(v) for k,v in where.items())]
    if len(result)!=1:
        raise ValueError((name,where,len(result)))
    return result[0]


def value(x,places=2):
    z=float(x)
    assert math.isfinite(z)
    if abs(z)<.5*10.**(-places):
        z=0.
    return f"{z:.{places}f}".replace("-","−")


def matrix(name,records,keys,head):
    assert len(keys)==len(head)-1
    lines=[[label,*[value(q[k],n) for k,n in keys]] for label,q in records]
    assert all(len(row)==len(head) for row in lines)
    return dict(label=name,head=head,rows=lines)


def main_records():
    result={}
    keys=[("ok10_pct",3),("ok2_pct",2),("edge10_pct",2),("miss_pct",3),("close_pct",2),("r3_ok10_pct",2),("lpips",4)]
    items=[("No edit","base"),("Sequential","sequential"),("Joint","joint"),("Plain attention","plain"),
           ("Pool","pool"),("External solve","external"),("Mute","blank"),("Sequential last","outside")]
    result["choice"]=matrix("Source actions",[(label,one("v3aq/summary",mode="raw",arm=a)) for label,a in items],
           keys,["Decision","10 cm","2 cm","Edge","Miss","Near","Center","LPIPS"])
    result["motion"]=matrix("Revisit",[(title,one(version+"/summary",domain="next",arm=a)) for title,version,a in [
        ("Original","v3ar","before"),("Adjacent","v3ar","adjacent"),("Isotropic","v3ay","isotropic"),
        ("Bearing","v3bb","bearing"),("Reference poses","v3ar","known")]],
        [("ok10_pct",2),("ok2_pct",2),("close_pct",2),("miss_pct",2),("psnr",2)],
        ["Trajectory","10 cm","2 cm","Near","Miss","PSNR"])
    act=json.loads(file("v3ba/audit.json").read_text())["groups"]
    result["factors"]=matrix("Counterfactual",[(label,act[a]["vs_union"]["ok10_pct"]) for label,a in [
        ("Estimated","sensor"),("Reference","known"),("No shift","sim0"),("30 mm shift","sim1")]],
        [(k,3) for k in ("camera","retirement","admission","change")],
        ["Source","Pose","Retire","Admit","Net"])
    sizes=[]
    for title,a in [("Original","prior"),("Erase","erase"),("Same area","round"),("Weaker axial","weak"),
                    ("Pixel width","pixel"),("Interval width","physical")]:
        q=one("v3be/totals",mode="checked",shift_mm=30,arm=a)
        for w in (12,23,42):
            level=one("v3be/cross_sections",mode="checked",shift_mm=30,arm=a,width_mm=w)
            assert int(level["lines"])==2592
            q[str(w)]=level["three_pct"]
        sizes.append((title,q))
    result["geometry"]=matrix("Sizes",sizes,[("ok10_pct",2),("thin_ok_pct",2),("close_pct",2),
           ("12",1),("23",1),("42",1),("r3_three_shape_pct",2),("r7_three_shape_pct",2)],
           ["Construction","10 cm","On strip","Near","12 mm","23 mm","42 mm","3 px","7 px"])
    items=[("GOFusion","go"),("Compact","compact"),("Joint","au4"),("Earlier joint","ah4"),
           ("Plain","plain4"),("Pool","pool4"),("Muted","mute4"),("Short","short4"),("Dense","au3")]
    for mode in ("raw","fixed"):
        result["clock_"+mode]=matrix("Clock",[(label,one("v3aw/paired/"+mode+"_summary",arm=a)) for label,a in items],
            [("process_s",2),("ratio",2),("ok10_pct",2),("ok2_pct",2),("edge10_pct",2),("miss_pct",3),
             ("mae_cm",2),("psnr",2),("ssim",4),("lpips",4),("peak_mib",0)],
            ["Program","s","Ratio","10 cm","2 cm","Edge","Miss","MAE","PSNR","SSIM","LPIPS","MiB"])
    sets=[]
    for title,a in [("GOFusion","go"),("Analytic","shared_color"),("Joint","au4"),("Plain attention","plain4"),
                    ("Pool","pool4"),("Muted","mute4"),("Earlier joint","ah4")]:
        v=one("v3av/paired/summary",arm=a)
        v["mb"]=float(v["bytes"])/1.e6
        sets.append((title,v))
    result["outdoor"]=matrix("First extension",sets,[("ok10_pct",3),("edge10_pct",2),("close_pct",2),
           ("miss_pct",3),("psnr",2),("ssim",4),("lpips",4),("mb",3)],
           ["Method","10 cm","Edge","Near","Miss","PSNR","SSIM","LPIPS","MB"])
    private=[(label,one("v3as/corridor",arm=a)) for label,a in [
                    ("Initial","none"),("Directional","direction"),("Peak only","peak"),
                    ("Protected","core"),("Same area","round")]]
    result["private"]=matrix("Repeated route",private,[("ok10_pct",3),("miss_pct",3),("r3_ok10_pct",3),
             ("r3_side_false_pct",2),("r3_three_shape_pct",4),("r7_three_shape_pct",4)],
           ["Intervention","10 cm","Miss","Center","Flanks","3 px","7 px"])
    angles=[]
    for label,noise in (("2 mm","sensor"),("7 mm","rough"),("Pose noise","jitter")):
        row={}
        for a in ("prior","round","weak","physical"):
            q=one("v3bg/summary",condition=noise,field="all",level="all",arm=a)
            assert int(q["rows"])==38880 and int(q["scenes"])==80
            row[a]=q["three_pct"]
        angles.append((label,row))
    result["incline"]=matrix("Oblique",angles,[(a,2) for a in ("prior","round","weak","physical")],
                             ["Input","Prior","Circle","Weak","Full"])
    cases=(("GOFusion","go"),("Analytic","compact"),("Old joint","old"),("Host pages","paged"),
           ("Sparse","packed"),("Prepared","prepared"),("Replace","replace"),("Five","five"),
           ("Four","four"),("Three","three"))
    stages=[(tag,one("v3bm/paired/raw_summary",arm=a)) for tag,a in cases]
    result["sparse"]=matrix("Device incidences",stages,
            [("process_s",2),("ratio",2),("ok10_pct",2),("ok2_pct",2),("edge10_pct",2),("miss_pct",3),
             ("mae_cm",2),("psnr",2),("ssim",5),("lpips",5),("peak_mib",0)],
            result["clock_raw"]["head"])
    cross=[]
    for group,label in (("v3bm/paired","First"),("v3bm/repeat","Repeat"),("v3bt/direct","Direct"),("v3bt/symmetric","Symmetric")):
        for a,title in (("go","GO"),("prepared","Ours")):
            cross.append((label+" / "+title,one(group+"/raw_summary",arm=a)))
    result["common"]=matrix("Full pipeline",cross,
        [("process_s",3),("ratio",2),("ok10_pct",2),("ok2_pct",2),("edge10_pct",2),("miss_pct",3),("close_pct",3),
         ("psnr",3),("ssim",5),("lpips",5),("peak_mib",0)],
        ["Batch / system","s","Ratio","10 cm","2 cm","Edge","Miss","Near","PSNR","SSIM","LPIPS","MiB"])
    methods=[("GOFusion","go"),("Compact","compact"),("Joint","au4"),("Plain","plain4"),("Pool","pool4"),("Muted","mute4")]
    result["scanner"]=matrix("Historical replay",[(name,one("v3bx/summary",panel="main",arm=a)) for name,a in methods],
        [("ok10_pct",3),("ok2_pct",2),("edge10_pct",2),("miss_pct",3),("close_pct",2),("ssim",5),("lpips",4),
         ("object_ok10_pct",2),("ring_close_pct",2)],["System","10 cm","2 cm","Edge","Miss","Near","SSIM","LPIPS","Object","Rim"])
    split=[]
    for tag,m in (("Raw","raw"),("Existing","fixed"),("Pinhole","pinhole"),("Bearing","bearing"),("Direct","direct")):
        def get(a,k="ok10_pct"):
            return float(one("v3br/summary",mode=m,arm=a)[k])
        split.append((tag,dict(score=get("relative"),anchor=get("relative")-get("origin"),
            joint=get("relative")-get("joint"),outside=get("relative")-get("external"),
            last=get("relative")-get("prior_outside"),lpips=get("relative","lpips")-get("joint","lpips"))))
    result["split"]=matrix("Camera evidence",split,[(k,5) for k in ("score","anchor","joint","outside","last","lpips")],
                ["Camera","10 cm","vs. sensor","vs. full","vs. external","vs. previous","LPIPS change"])
    return result


def chart():
    # Vector chart. Axis units remain percentages, not angular errors or training losses.
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="340" viewBox="0 0 1140 340">',
         '<rect width="1140" height="340" fill="white"/>']
    ink="#122e42"
    teal="#006e67"
    rust="#a34728"
    muted="#526b7a"
    gray="#8fa0a7"
    def txt(x,y,s,sz=18,fill=ink,anchor="start",bold=False):
        weight="bold" if bold else "normal"
        out.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-size="{sz}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def line(x,y,u,v,color="#d2dbde",width=1.3):
        out.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    def mark(x,y,color,code):
        if code==0:
            out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="1"/>')
        elif code==1:
            out.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{color}"/>')
        else:
            out.append(f'<path d="M{x} {y-6} l6 12 h-12 Z" fill="{color}"/>')
    txt(2,23,"A   Camera response",21,ink,bold=True)
    txt(540,23,"B   Later views of a changing room",21,ink,bold=True)
    txt(2,53,"10 cm correct (%)",17,muted)
    txt(540,53,"10 cm correct (%)",17,muted)
    line(516,12,516,325,"#c3cfd3",2.)
    for t in (83.13,83.15,83.17,83.19):
        y=265.-(t-83.13)*2700.
        line(76,y,478,y)
        txt(66,y+6,value(t),16,muted,"end")
    for i,t in enumerate(("0","0.25","0.50","0.75","1")):
        txt(87+94*i,290,t,17,ink,"middle")
    txt(275,325,"Fraction of action-induced motion",17,muted,"middle")
    for j,(a,tag,col) in enumerate((("joint","Joint",rust),("outside","Sequential",teal))):
        prev=None
        for i,t in enumerate(("t000","t025","t050","t075","t100")):
            q=float(one("v3az/summary",choice=a,transform=t)["ok10_pct"])
            x,y=87+94*i,265.-(q-83.13)*2700.
            if prev:
                line(*prev,x,y,col,3.)
            mark(x,y,col,j)
            prev=x,y
        mark((220,325)[j],48,col,j)
        txt((236,342)[j],54,tag,17,col,bold=True)
    times=(56,108,161,213,265,317,370,422)
    for t in range(0,101,25):
        y=265.-t*1.8
        line(597,y,1123,y)
        txt(587,y+5,t,16,muted,"end")
    for i,v in enumerate(times):
        txt(613+i*70,290,v,16,ink,"middle")
    txt(858,325,"Common writes at the cut",17,muted,"middle")
    for j,(ver,a,tag,col) in enumerate((("v3ar","before","Original",gray),("v3ay","isotropic","Isotropic",teal),
                                       ("v3bb","bearing","Bearing",rust))):
        x0=(748,881,1010)[j]
        mark(x0,48,col,j)
        txt(x0+12,54,tag,17,col,bold=True)
        for i,t in enumerate(times):
            q=float(one(ver+"/cases",cut=t,arm=a)["ok10_pct"])
            x,y=613+i*70+14*(j-1),265.-1.8*q
            out.append(f'<rect x="{x-5.6}" y="{y}" width="11.2" height="{265-y}" fill="{col}" opacity=".82"/>')
            mark(x,y,col,j)
    out.append("</svg>")
    return "\n".join(out)+"\n"


def check_images():
    samples=list(csv.DictReader((HERE/"visuals/samples.csv").open()))
    assert len(samples)==5
    for q in samples:
        path=HERE/"visuals"/(q["figure"]+".png")
        assert sha256(path.read_bytes()).hexdigest()==q["output"]
        if q["figure"]=="message":
            source=one("reel/message",scene=q["scene"],index=q["index"])
            assert q["source"]==source["joint_29_table"] and q["capture"]==source["capture"]
            assert int(q["gain"])-int(q["loss"])==int(source["net"])
        else:
            source=one("v3be/simulation",mode="checked",test=q["scene"],arm=q["condition"])
            assert q["source"]==source["table"] and q["capture"]==source["image"]


def material():
    BOUND.clear()
    data=main_records()
    plot=chart()
    check_images()
    assets={"numbers.json":json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
            "visuals/response.svg":plot,"identities.json":json.dumps(BOUND,indent=2,sort_keys=True)+"\n"}
    return data,assets


def verify(write=False):
    tables,items=material()
    for name,content in items.items():
        path=HERE/name
        if write:
            path.write_bytes(content.encode("utf8"))
        assert path.read_text("utf8")==content,name
    n=sum(len(q["rows"])*(len(q["head"])-1) for q in tables.values())
    print(len(tables),"tables",n,"cells",len(BOUND),"data sources",len(items),"derived files")


if __name__=="__main__":
    assert __debug__
    verify(sys.argv[1:]==["--generate"])
