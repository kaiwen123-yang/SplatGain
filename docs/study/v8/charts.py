"""Produce print-scale SVG figures from published scene-level data. Standard library only."""
from html import escape
from pathlib import Path
import sys

HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.v8_report import collect
from experiments.v8_check import table,index,HERE

INK="#153743"
TEAL="#00746A"
BLUE="#366891"
CLAY="#AB4828"
MID="#627880"
GRID="#C6D4D3"


class Figure:
    def __init__(self,width,height):
        self.a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height}pt" viewBox="0 0 {width} {height}">']
        self.a.append('<g font-family="DejaVu Sans" fill="#153743">')

    def text(self,x,y,text,size=8.,color=INK,anchor="start",bold=False):
        w="bold" if bold else "normal"
        self.a.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}" fill="{color}">{escape(str(text))}</text>')

    def rect(self,x,y,w,h,color):
        self.a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def dot(self,x,y,r,color):
        self.a.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def line(self,x1,y1,x2,y2,color=GRID,stroke=.55):
        self.a.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{stroke}"/>')

    def finish(self):
        return ("\n".join(self.a)+"\n</g></svg>\n").encode()


def speed(record):
    f=Figure(516,155)
    f.text(1,10,"A   Process wall time (s)",9,TEAL,bold=True)
    f.text(273,10,"B   Peak GPU memory (MiB)",9,TEAL,bold=True)
    names=["GOFusion","Coarse","Short","All writes"]
    for i,v in enumerate(record["panels"]["budget"]):
        color=(CLAY,MID,BLUE,TEAL)[i]
        y=30+i*26
        f.text(2,y+3,names[i],8.1,INK,bold=True)
        f.rect(58,y-5,v["seconds"]*1.7,10,color)
        f.text(64+v["seconds"]*1.7,y+3,f'{v["seconds"]:.2f}',8.2,color,bold=True)
        f.rect(279,y-5,v["peak"]*.061,10,color)
        f.text(284+v["peak"]*.061,y+3,f'{int(v["peak"]):,}',8.2,color,bold=True)
    for x,scale,levels in ((58,1.7,[0,30,60,90]),(279,.061,[0,1000,2000,3000])):
        f.line(x,129,x+levels[-1]*scale,129)
        for a in levels:
            f.line(x+scale*a,127,x+scale*a,132)
            f.text(x+scale*a,143,a,7.5,MID,"middle")
    return f.finish()


def corridor(data):
    f=Figure(516,191)
    f.text(1,11,"A   Revisit accuracy at 10 cm (%)",9,TEAL,bold=True)
    f.text(270,11,"B   Errors and correct readings (%)",9,TEAL,bold=True)
    v=[t for t in data["corridor"]if t["camera"]=="x1"]
    def at(name,step=0):
        return next(r for r in v if r["key"]==name and r["step"]==step)
    y=lambda value:144-(value-24)*7.3
    x=lambda i:34+i*49
    for k in (25,30,35,40):
        f.line(30,y(k),235,y(k))
        f.text(23,y(k)+3,k,7.6,MID,"end")
    for a,label in enumerate(["24","96","288","768","2,304"]):
        f.text(x(a),154,label,7.5,MID,"middle")
    for key,color in (("map",CLAY),("separate",MID)):
        yy=y(at(key)["scores"][0])
        f.line(30,yy,235,yy,color,1)
    for key,color in (("local",BLUE),("small_pose",TEAL)):
        vals=[at(key,j)["scores"][0]for j in (24,96,288,768,2304)]
        for i in range(1,len(vals)):
            f.line(x(i-1),y(vals[i-1]),x(i),y(vals[i]),color,1.8)
        for i,val in enumerate(vals):
            f.dot(x(i),y(val),2.35,color)
    f.text(237,y(at("small_pose",2304)["scores"][0])-5,"38.25",8.,TEAL,"end",True)
    for i,(name,c)in enumerate([("Local clock",BLUE),("Small + pose",TEAL),("Original",CLAY),("Two layers",MID)]):
        a=7+(i%2)*126
        b=172+(i//2)*13
        f.line(a,b-2,a+14,b-2,c,2)
        f.text(a+18,b,name,7.7,INK)
    for i,(key,n,name)in enumerate([("map",0,"Original"),("separate",0,"Two layers"),("small_pose",2304,"2,304 steps")]):
        values=at(key,n)["scores"]
        y0=32+39*i
        f.text(271,y0,name,8.2,INK,bold=True)
        f.text(512,y0,f'{values[4]:.2f}% missing',7.7,MID,"end")
        start=271
        for j,color in zip((0,2,3,4),(TEAL,CLAY,BLUE,"#956CAF"),strict=True):
            width=values[j]*2.41
            f.rect(start,y0+4,width,17,color)
            if width>30:
                f.text(start+width/2,y0+15,f"{values[j]:.1f}",7.8,"white","middle",True)
            start+=width
    for i,(label,col)in enumerate([("Correct",TEAL),("Too near",CLAY),("Too far",BLUE),("Missing","#956CAF")]):
        a=272+(i%2)*121
        b=157+(i//2)*15
        f.rect(a,b-7,8,8,col)
        f.text(a+12,b,label,7.7)
    return f.finish()


def effects(data):
    f=Figure(516,130)
    f.text(1,11,"Difference in 10 cm accuracy (percentage points)",9,TEAL,bold=True)
    items=[r for r in data["actors"]if r["stage"]=="rendered" and r["metric"]=="ok10_pct"]
    x=lambda value:201+3220*value
    for k in (-.02,0,.02,.04,.06):
        p=x(k)
        f.line(p,23,p,108,INK if k==0 else GRID,.8 if k==0 else .42)
        f.text(p,121,format(k,".2f"),7.6,MID,"middle")
    titles={"plain":"Plain attention","pool":"Gated pooling","outer":"External solve"}
    for i,d in enumerate(items):
        y=36+29*i
        f.text(1,y+3,"Joint minus "+titles[d["opponent"]],8.1,INK,bold=True)
        f.line(x(d["omit_min"]),y,x(d["omit_max"]),y,"#AACDC3",6)
        f.dot(x(d["mean"]),y,3.5,TEAL)
        f.text(513,y+3,format(d["mean"],"+.5f"),8.3,TEAL,"end",True)
    return f.finish()


def profiles(data):
    f=Figure(516,159)
    axes=[("old",2330,"A   Four original objects"),("internal",1010,"B   Four internal objects")]
    for j,(cohort,max_n,header) in enumerate(axes):
        dx=262*j
        f.text(dx+1,11,header,9,TEAL,bold=True)
        rows=data["objects"][cohort]["all"]
        for i,(idx,title) in enumerate([(0,"Compact"),(2,"Depth fit"),(3,"Outline fit"),(5,"Joint + colour")]):
            rec=rows[idx]
            assert rec["n3"]==max_n
            y=36+i*24
            f.text(dx+2,y+3,title,8.0,INK,bold=i==3)
            f.rect(dx+76,y-5,.65*rec["h3"],10,TEAL if i==3 else BLUE)
            f.text(dx+81+.65*rec["h3"],y+3,rec["h3"],8.2,INK,bold=True)
        f.line(dx+76,126,dx+206,126)
        for m in (0,100,200):
            px=dx+76+.65*m
            f.line(px,125,px,129)
            f.text(px,139,m,7.5,MID,"middle")
        f.text(dx+1,155,f"Strict hits at 3 px, out of {max_n:,}",7.7,MID)
    return f.finish()


def retention(data):
    f=Figure(516,174)
    f.text(0,10,"10 cm accuracy after the learned edit minus the protected start (percentage points)",9,TEAL,bold=True)
    feed=data["protected"]["scenes"]
    rows=sorted([(s,q["odds"][0]-q["separate"][0])for s,q in feed.items()],key=lambda x:-x[1])
    assert len(rows)==22 and sum(x>0 for s,x in rows)==19
    for column in range(2):
        x=column*261
        f.line(x+138,19,x+138,160,INK,.52)
        for i,(s,delta)in enumerate(rows[11*column:11*column+11]):
            y=24+13.1*i
            colour=TEAL if delta>0 else CLAY
            f.text(x+1,y+3,s.replace("_"," "),7.5)
            f.rect(x+138+min(0.,31*delta),y-3.4,31*abs(delta),7,colour)
            f.text(x+250,y+3,format(delta,"+.3f"),7.6,colour,"end",True)
        for label in (0,1,2):
            f.text(x+138+31*label,172,label,7.3,MID,"middle")
    return f.finish()


def confirmation(data):
    lines=data["timing"]["validation"]
    sg=[q for q in lines if q["arm"]=="odds"]
    assert len(sg)==8 and sum(q["quiet"]for q in sg)==5
    f=Figure(516,153)
    f.text(1,10,"A   Per-pair speed ratio",9,TEAL,bold=True)
    f.text(263,10,"B   Accuracy at 10 cm across five pairs",9,TEAL,bold=True)
    y=lambda v:118-5.6*v
    for v in (0,5,10,15):
        f.line(23,y(v),238,y(v),MID if v==10 else GRID,.9 if v==10 else .42)
        f.text(15,y(v)+2.5,v,7.,MID,"end")
    for i,r in enumerate(sg):
        x=28+26.5*i
        colour=TEAL if r["quiet"]else "#a4aeb5"
        f.rect(x,y(r["speed"]),17,118-y(r["speed"]),colour)
        f.text(x+8.5,y(r["speed"])-4,format(r["speed"],".1f"),7.2,INK,"middle")
        f.text(x+8.5,129,"P"+r["rep"],7.3,MID,"middle")
    for x,color,s in ((23,TEAL,"No GPU overlap seen"),(147,"#a4aeb5","Overlap")):
        f.rect(x,139,8,8,color)
        f.text(x+12,146,s,7.6)
    rows=index(table(HERE/"validation_score.csv"),"scene arm")
    for j,s in enumerate(("1_desk","1_desk2","1_xyz","1_room")):
        yy=30+j*25
        f.text(265,yy+2.6,s[2:],8.,INK)
        for i,a in enumerate(("go","odds")):
            vals=[float(rows[s,a+"_"+r["rep"]]["ok10_pct"])for r in sg if r["quiet"]]
            value=sum(vals)/len(vals)
            col=CLAY if not i else TEAL
            end=300+1.84*value
            f.rect(300,yy+i*8-6,end-300,6,col)
            f.text(end+4,yy+i*8-.5,format(value,".2f"),7.1,col)
    f.line(300,118,484,118)
    for z in (0,25,50,75,100):
        f.text(300+z*1.84,129,z,7.2,MID,"middle")
    for x,col,s in ((299,CLAY,"GOFusion"),(382,TEAL,"SplatGain")):
        f.rect(x,139,8,8,col)
        f.text(x+12,146,s,7.6)
    return f.finish()


def directional(_data,latest=False):
    tag,arm=("prefetch","ahead")if latest else("color","vector")
    values=table(HERE/(tag+"_pairs.csv"))
    sg=[dict(r,speed=float(r["speed"]),quiet=int(r["paired"]))for r in values if r["arm"]==arm]
    assert len(sg)==8 and sum(q["quiet"] for q in sg)==(7 if latest else 8)
    assert sum(q["speed"]>=10 for q in sg if q["quiet"])==6
    f=Figure(516,153)
    f.text(1,10,"A   Per-pair speed ratio",9,TEAL,bold=True)
    f.text(263,10,"B   Accuracy at 10 cm across seven pairs" if latest else "B   Accuracy at 10 cm across eight pairs",9,TEAL,bold=True)
    y=lambda v:118-5.6*v
    for v in (0,5,10,15):
        f.line(23,y(v),238,y(v),MID if v==10 else GRID,.9 if v==10 else .42)
        f.text(15,y(v)+2.5,v,7.,MID,"end")
    for i,r in enumerate(sg):
        x=28+26.5*i
        colour=(TEAL if r["speed"]>=10 else CLAY)if r["quiet"]else MID
        f.rect(x,y(r["speed"]),17,118-y(r["speed"]),colour)
        height=min(y(r["speed"])-4,y(10)-4) if latest else y(r["speed"])-4
        f.text(x+8.5,height,format(r["speed"],".1f"),7.2,INK,"middle")
        f.text(x+8.5,129,"P"+r["rep"],7.3,MID,"middle")
    for x,color,s in ((23,TEAL,"At least 10×"),(121,CLAY,"Below 10×")):
        f.rect(x,139,8,8,color)
        f.text(x+12,146,s,7.6)
    rows=index(table(HERE/(tag+"_clock_score.csv")),"scene arm")
    for j,s in enumerate(("1_desk","1_desk2","1_xyz","1_room")):
        yy=30+j*25
        f.text(265,yy+2.6,s[2:],8.,INK)
        for i,a in enumerate(("go",arm)):
            vals=[float(rows[s,a+"_"+r["rep"]]["ok10_pct"])for r in sg if r["quiet"]]
            value=sum(vals)/len(vals)
            col=CLAY if not i else TEAL
            end=300+1.84*value
            f.rect(300,yy+i*8-6,end-300,6,col)
            f.text(end+4,yy+i*8-.5,format(value,".2f"),7.1,col)
    f.line(300,118,484,118)
    for z in (0,25,50,75,100):
        f.text(300+z*1.84,129,z,7.2,MID,"middle")
    for x,col,s in ((299,CLAY,"GOFusion"),(382,TEAL,"SplatGain")):
        f.rect(x,139,8,8,col)
        f.text(x+12,146,s,7.6)
    return f.finish()


def transfer(_data):
    info=table(HERE/"prospective_input.csv")
    records=index(table(HERE/"transfer_read.csv"),"scene camera arm")
    f=Figure(516,167)
    f.text(1,10,"A   Shared inputs",9,TEAL,bold=True)
    f.text(165,10,"B   Original camera (%)",9,TEAL,bold=True)
    f.text(347,10,"C   Local reference anchor (%)",9,TEAL,bold=True)
    for i,q in enumerate(info):
        s=q["scene"]
        yy=27+i*19
        f.text(1,yy+2.8,s.replace("_"," "),7.8 if len(s)<23 else 7.,INK)
        f.text(150,yy+2.5,q["writes"]+"/"+q["planned"],7.5,CLAY if q["complete"]=="0"else MID,"end")
    for start,c in ((166,"first"),(348,"previous")):
        for a in (0,25,50,75,100):
            x=start+1.56*a
            f.line(x,18,x,133,GRID,.44)
            f.text(x,143,a,7.0,MID,"middle")
        for i,q in enumerate(info):
            yy=27+i*19
            x1,x2=[start+1.56*float(records[q["scene"],c,m]["ok10_pct"])for m in ("go","odds_11")]
            f.line(x1,yy,x2,yy,"#abbec4",2.0)
            f.dot(x1,yy,3.1,CLAY)
            f.dot(x2,yy,3.1,TEAL)
    f.text(1,161,"Admitted / planned writes",7.5,MID)
    for x,col,s in ((170,CLAY,"GOFusion"),(257,TEAL,"SplatGain")):
        f.dot(x,158,3.3,col)
        f.text(x+8,161,s,7.6)
    f.text(508,161,"Local anchors in C use reference poses",7.,MID,"end")
    return f.finish()


def surface(_data):
    f=Figure(516,158)
    source=index(table(HERE/"surface_summary.csv"),"group method mm arm")
    labels=("1_desk","1_desk2","1_xyz","1_room","all")
    f.text(1,10,"A   Surface F1 at 5 cm (%)",9,TEAL,bold=True)
    f.text(264,10,"B   Repeated foreground per 1,000 cells",9,TEAL,bold=True)
    for x,k,low,high,ticks in ((43,"f5",45,75,(45,55,65,75)),(306,"far_front_per_k",0,12,(0,4,8,12))):
        at=lambda t:x+201*(t-low)/(high-low)
        f.rect(x-38,99,242,17,"#e9f2f0")
        for tick in ticks:
            xx=at(tick)
            f.line(xx,18,xx,118)
            f.text(xx,128,tick,7.4,MID,"middle")
        for i,s in enumerate(labels):
            y=28+i*20
            f.text(x-37,y+2.7,"Mean" if s=="all" else s[2:],8,INK,bold=s=="all")
            a,b=[float(source[s,"expected","20",m][k]) for m in ("go","odds")]
            f.line(at(a),y,at(b),y,"#9bb0b5",1.5)
            f.dot(at(a),y-1.7,3.5,CLAY)
            f.dot(at(b),y+1.7,3.5,TEAL)
    for x,col,label in ((8,CLAY,"GOFusion"),(103,TEAL,"SplatGain")):
        f.dot(x,146,3.5,col)
        f.text(x+9,149,label,8.,INK)
    f.text(512,149,"Expected depth   /   20 mm grid   /   eight paired runs",7.8,MID,"end")
    return f.finish()


def attribution(_data):
    from statistics import mean
    f=Figure(516,164)
    effects=index(table(HERE/"exchange_effect.csv"),"group condition source target metric")
    f.text(1,10,"A   Accuracy contribution at 10 cm (pp)",9,TEAL,bold=True)
    f.text(277,10,"B   Local translation RMS (mm)",9,TEAL,bold=True)
    x=lambda v:173+75*v
    for z in (-1.5,-1.,-.5,0.,.5,1.):
        f.line(x(z),18,x(z),126,GRID if z else MID,.5 if z else 1.)
        f.text(x(z),136,f"{z:g}",7.3,MID,"middle")
    for i,(g,label) in enumerate((("TUM","TUM"),("ETH3D","ETH3D"),("scans","Scans"),("corridor","Corridor"),("public","Public"))):
        y=29+i*21.5
        f.text(1,y+2.6,label,8.2,INK,bold=g=="public")
        r=effects[g,"natural","raw","joint","ok10_pct"]
        for j,(col,k) in enumerate(((BLUE,"camera"),(TEAL,"surface"))):
            v=float(r[k])
            f.rect(min(x(0),x(v)),y-7+j*8,abs(x(0)-x(v)),6,col)
    data=table(HERE/"admission_mocap.csv")
    for v in (0,10,20,30):
        xx=343+5.25*v
        f.line(xx,18,xx,126)
        f.text(xx,136,v,7.3,MID,"middle")
    for i,(g,label) in enumerate((("separate","Input"),("joint","Joint"),("guard__joint","Checked J"),
                                 ("unpaired","Unpaired"),("guard__unpaired","Checked U"))):
        y=29+i*21.5
        f.text(278,y+2.6,label,8,INK)
        a,b=[mean(float(z["local_mm"]) for z in data if z["condition"]==c and
              (z["arm"]==g or z["arm"][:-3]==g))for c in ("natural","offset")]
        f.line(343+5.25*a,y,343+5.25*b,y,"#abc0c1",2.)
        f.dot(343+5.25*a,y,3.5,TEAL)
        f.dot(343+5.25*b,y,3.5,CLAY)
    for x,col,label in ((58,BLUE,"Camera"),(148,TEAL,"Surface"),(340,TEAL,"Natural"),(429,CLAY,"Perturbed")):
        f.rect(x,148,8,8,col)
        f.text(x+13,155,label,7.8)
    return f.finish()


def resolution(_data):
    f=Figure(516,145)
    r=index(table(HERE/"grid_summary.csv"),"group width spacing model reader")
    for i,(title,col,maxval)in enumerate((("A   Depth within 2 cm (%)","ok2",100),
                                         ("B   Narrow profiles (%)","r3_pct",60),
                                         ("C   Full-image PSNR (dB)","psnr",40))):
        left=176*i
        f.text(left+1,10,title,8.65,TEAL,bold=True)
        y=lambda t:107-80*t/maxval
        for tick in range(5):
            value=tick*maxval/4
            f.line(left+23,y(value),left+157,y(value))
            f.text(left+19,y(value)+2.5,int(value),7,MID,"end")
        for j,w in enumerate(("160","320","640")):
            x=left+33+j*46
            f.text(x+13,117,w,7.4,MID,"middle")
            for k,(s,m,c)in enumerate((("external","go",CLAY),("4","vector",TEAL))):
                v=float(r["intact",w,s,m,"band_ray"][col])
                f.rect(x+14*k,y(v),12,107-y(v),c)
                if j==2:
                    f.text(x+14*k+6,y(v)-3.5-(9 if k and col=="ok2"else 0),format(v,".1f"),6.95,c,"middle",True)
    for x,c,t in ((103,CLAY,"GOFusion"),(184,TEAL,"Directional map")):
        f.rect(x,132,8,8,c)
        f.text(x+12,139,t,7.9)
    f.text(310,139,"Horizontal axis is input width in pixels",7.5,MID)
    return f.finish()


def missing(_data):
    ref=index(table(HERE/"unranged_read.csv"),"scene width arm")
    z=index(table(HERE/"composite_regions.csv"),"scene width region")
    f=Figure(516,146)
    for j,(label,mx)in enumerate((("A   Pixels without depth (%)",3.),("B   Share of error (%)",100.),("C   Image PSNR (dB)",40.))):
        s=177*j
        f.text(s+1,10,label,8.7,TEAL,bold=True)
        x=lambda t:s+24+117*t/mx
        for a in range(4 if j==0 else 5):
            t=a*(mx/(3 if j==0 else 4))
            f.line(x(t),20,x(t),108)
            f.text(x(t),118,int(t),7,MID,"middle")
        for i in range(4):
            scene=str(i)+"_clean_intact_natural"
            init=ref[scene,"640","mix"]
            absent=z[scene,"640","empty"]
            y=29+i*23
            f.text(s+2,y+2.5,"T"+str(i),7.6,INK)
            if j<2:
                val=100.*int(absent["pixels"if j==0 else "mix"])/int(init["pixels"if j==0 else"sse"])
                f.rect(x(0),y-4,max(.4,x(val)-x(0)),8,CLAY if j else BLUE)
                f.text(x(val)+3,y+2.5,format(val,".2f"if j==0 else ".1f"),7.,INK)
            else:
                a,b=[float(ref[scene,"640",key]["psnr"])for key in ("mix","fit")]
                f.line(x(a),y,x(b),y,MID,1.5)
                f.dot(x(a),y,3.8,CLAY)
                f.dot(x(b),y,2.8,TEAL)
                f.text(x(b)+6,y+2.5,format(b,".1f"),7.4,INK)
    f.text(2,140,"T0–T3 are paths through the same room",7.7,MID)
    for x,c,t in ((263,CLAY,"Original"),(349,TEAL,"Unmeasured-ray colour")):
        f.rect(x,133,8,8,c)
        f.text(x+12,140,t,7.7)
    return f.finish()


def response(_data):
    f=Figure(516,149)
    records=index(table(HERE/"contrast_effect.csv"),"group reference metric")
    for j,(arms,lo,hi,label)in enumerate((
        ((("plain","Attention"),("bias","Bias"),("absolute","Unsigned"),("shuffled","Permuted"),("outer","External")),
           -.0035,.0035,"A   Other trained models (pp)"),
        ((("parent","Parent"),("pool","Pool"),("mute","No feedback"),("no_shape","No profile"),("nobias","No pairs")),
           -.065,.065,"B   Starting point and ablations (pp)"))):
        left=j*267
        f.text(left+1,10,label,9,TEAL,bold=True)
        x=lambda v:left+64+176*(v-lo)/(hi-lo)
        scale=.003 if j==0 else .06
        for v in (-scale,0,scale):
            f.line(x(v),20,x(v),112,MID if v==0 else GRID,.9 if v==0 else .6)
            f.text(x(v),124,"0"if v==0 else format(v,".3f"if j==0 else ".2f"),7.7,MID,"middle")
        for i,(key,name)in enumerate(arms):
            r=records["public",key,"ok10_pct"]
            y=29+i*19
            f.text(left+1,y+2.4,name,7.5)
            d,l,h=[float(r[k])for k in ("delta","omit_low","omit_high")]
            c=TEAL if d>0. else CLAY
            f.line(x(l),y,x(h),y,c,1.6)
            f.dot(x(d),y,3.3,c)
    f.text(1,143,"Difference in percentage points between signed transport and each control. The horizontal scales differ.",8.,MID)
    return f.finish()


def boundary(_data):
    f=Figure(516,148)
    r=index(table(HERE/"support_field_summary.csv"),"group width reader arm")
    for i,(group,w,label)in enumerate((("fr1","160","A   Four office sequences"),("intact","640","B   Synthetic room"))):
        xx=269*i
        f.text(xx+1,10,label,9,TEAL,bold=True)
        xlo,xhi,ylo,yhi= (3.5,6.8,.10,.65) if not i else (.2,1.2,23.,31.)
        x=lambda a:xx+28+195*(a-xlo)/(xhi-xlo)
        y=lambda a:112-83*(a-ylo)/(yhi-ylo)
        for v in ((4,5,6)if not i else (.2,.5,.8,1.1)):
            f.line(x(v),24,x(v),113)
            f.text(x(v),124,v,7.7,MID,"middle")
        for u in ((.2,.4,.6)if not i else (24,27,30)):
            f.line(xx+27,y(u),xx+224,y(u))
            f.text(xx+21,y(u)+2.4,u,7.7,MID,"end")
        for key,name,color in (("unchanged","Original",MID),("tensor","Shape",BLUE),("mass","Compensated",TEAL),("peak","Peak",CLAY)):
            v=r[group,w,"band_ray",key]
            a,b=x(float(v["close"])),y(float(v["r3"]))
            f.dot(a,b,3.9,color)
            end=key=="peak"
            f.text(a+(-6 if end else 6),b-3,name,7.5,color,"end"if end else "start",True)
    f.text(258,143,"Horizontal axis   Too near (%)          Vertical axis   Strict three-pixel recovery (%)",8.,MID,"middle")
    return f.finish()


def prefetch(record):
    return directional(record,latest=True)


def spatial_timed(_data):
    source=index(table(HERE.parent/"v9/surface_summary.csv"),"group scene method mm arm")
    f=Figure(516,139)
    f.text(2,10,"A   F1 within 5 cm at a 20 mm grid (%)",9,TEAL,bold=True)
    f.text(267,10,"B   Persistent false foreground per 1,000 cells",9,TEAL,bold=True)
    f.text(267,23,"Change from GOFusion. Lower is better.",7.5,MID)
    for j,(mm,c) in enumerate((("20",TEAL),("40",BLUE))):
        x=270+110*j
        f.rect(x,124,8,8,c)
        f.text(x+12,131,mm+" mm",7.6,MID)
    for i,(key,c) in enumerate((("GOFusion",CLAY),("SplatGain",TEAL))):
        x=25+100*i
        f.dot(x,128,3.3,c)
        f.text(x+8,131,key,7.6,MID)
    for u in (50,60,70,80):
        x=49+(u-45)*5
        f.line(x,20,x,101)
        f.text(x,113,u,7.4,MID,"middle")
    zero=437
    for u in (-8,-4,0,4):
        f.line(zero+u*12.8,28,zero+u*12.8,101,MID if not u else GRID)
        f.text(zero+u*12.8,113,u,7.4,MID,"middle")
    for i,s in enumerate(("1_desk","1_desk2","1_xyz","1_room")):
        y=33+20*i
        f.text(2,y+2,s[2:],8.)
        f.text(267,y+2,s[2:],8.)
        def pair(k,mm):
            return [float(source["paired",s,"expected",mm,a][k])for a in ("go","ahead")]
        p,q=pair("f5","20")
        x=lambda t:49+(t-45)*5
        f.line(x(p),y,x(q),y,MID,1.1)
        for v,r,col in ((p,-1,CLAY),(q,1,TEAL)):
            f.dot(x(v),y,3.6,col)
            f.text(x(v)+r*5.6,y+2.3,format(v,".1f"),7.3,col,"end" if r<0 else "start")
        for j,(mm,col)in enumerate((("20",TEAL),("40",BLUE))):
            a,b=pair("far_front_per_k",mm)
            delta=b-a
            yy=y-6+j*7.5
            f.rect(min(zero,zero+delta*12.8),yy,12.8*abs(delta),5.8,col)
            right=delta>0
            f.text(zero+delta*12.8+(4 if right else -4),yy+5.45,format(delta,"+.2f"),7.,
                   CLAY if right else col,"start"if right else"end",True)
    return f.finish()


def tradeoff(_data):
    source=index(table(HERE.parent/"v9/partition_summary.csv"),"group reader method")
    f=Figure(516,142)
    rows=(("clean","Clean"),("noise","Noisy"),("fr1","TUM"),("corridor","Hall"))
    for j,(metric,title)in enumerate((("r3","A   Three-pixel profiles"),("r7","B   Seven-pixel profiles"),("close","C   Too near"))):
        xx=173*j
        f.text(1+xx,10,title,9,TEAL,bold=True)
        f.text(1+xx,23,"Original",7.5,MID)
        f.text(101+xx,23,"Edited",7.5,MID)
        for i,(s,label)in enumerate(rows):
            a,b=[float(source[s,"core",k][metric])for k in ("empty","conditional")]
            y=39+21*i
            p=4 if s=="corridor"else 3
            f.text(xx+1,y,label,7.3,INK)
            f.text(xx+71,y,format(a,f".{p}f"),7.8,MID,"end")
            f.line(xx+77,y-3,xx+94,y-3,MID)
            f.dot(xx+94,y-3,1.65,CLAY if j==2 else TEAL)
            f.text(xx+101,y,format(b,f".{p}f"),7.8,CLAY if j==2 else TEAL,"start",True)
            f.line(xx+1,y+6,xx+152,y+6)
    f.text(1,128,"Each row averages three model seeds within each trajectory, then averages trajectories. All values are percentages.",8.,MID)
    return f.finish()


def office(_data):
    rows=index(table(HERE.parent/"v9/office_read.csv"),"path sensor width arm reader")
    f=Figure(516,129)
    for j,(field,total,title,scale,marks)in enumerate((
            ("ok10","valid","A   Within 10 cm",24.,(-2,0,2)),("ok2","valid","B   Within 2 cm",2.75,(-20,0,20)),
            ("r3_hit","r3_n","C   Three-pixel recovery",2.75,(-20,0,20)))):
        left=173*j
        f.text(left+1,9,title,9,TEAL,bold=True)
        centre=left+89
        for tick in marks:
            x=centre+tick*scale
            f.line(x,19,x,90,MID if tick==0 else GRID,.8 if tick==0 else .5)
            f.text(x,100,tick,7.3,MID,"middle")
        for i in range(4):
            y=26+i*19
            f.text(left+1,y+3,"P"+str(i),7.6,INK)
            for h,(source,color)in enumerate((("clean",TEAL),("noise",CLAY))):
                a,b=[rows[str(i),source,"640",m,"band_ray"]for m in ("go","mass")]
                assert a[total]==b[total]
                value=100.*(int(b[field])-int(a[field]))/int(a[total])
                x=centre+value*scale
                yy=y-2.7+h*6.1
                f.line(centre,yy,x,yy,color,2.)
                f.dot(x,yy,2.45,color)
                sign=1 if value>=0 else -1
                f.text(x+4.2*sign,yy+2.25,format(value,".1f") if j else format(value,".2f"),
                       6.3,color,"start"if sign>0 else"end")
    for i,(title,color)in enumerate((("Clean",TEAL),("Noisy",CLAY))):
        f.dot(8+62*i,119,3.5,color)
        f.text(15+62*i,122,title,8.,INK)
    f.text(136,122,"SplatGain minus GOFusion (percentage points). Left of zero favours GOFusion.",8.,MID)
    return f.finish()


def cold_clips(_data):
    r=index(table(HERE.parent/"v9/shared_clip_pairs.csv"),"scene arm reader rep")
    f=Figure(516,127)
    f.text(1,10,"A   Time ratio per cold launch",9,TEAL,bold=True)
    f.text(225,10,"B   Quality and memory tests passed per recording",9,TEAL,bold=True)
    for tick in (0,2,4,6,8,10):
        x=35+16*tick
        f.line(x,22,x,101,CLAY if tick==10 else GRID)
        f.text(x,112,str(tick)+"×",7.1,MID,"middle")
    keys=("ok10","ok2","close","distant","miss","psnr","ssim","lpips","gpu_delta")
    labels=("10 cm","2 cm","Near","Far","Miss","PSNR","SSIM","LPIPS","GPU")
    for i,k in enumerate(labels):
        f.text(265+i*28.8,25,k,7.,MID,"middle",True)
    for i,s in enumerate(("1_desk","1_desk2","1_xyz","1_room")):
        y=37+17.5*i
        f.text(0,y+2,s[2:],7.5,INK)
        f.text(218,y+2,s[2:],7.4,INK)
        a,b=[r[s,"profile","expected",j]for j in ("0","1")]
        for j,t in enumerate((a,b)):
            x=35+16*float(t["speed"])
            yy=y-3.3+j*6.6
            f.line(35,yy,x,yy,TEAL if not j else BLUE,2.2)
            f.dot(x,yy,2.25,TEAL if not j else BLUE)
        f.text(40+16*max(float(t["speed"])for t in (a,b)),y+2.5,
               format(.5*(float(a["speed"])+float(b["speed"])),".2f"),7.4,MID)
        for j,k in enumerate(keys):
            sign=-1 if k in ("close","distant","miss","lpips","gpu_delta")else 1
            wins=sum(float(t[k])*sign>=0. for t in (a,b))
            f.rect(251.7+j*28.8,y-7,26.5,14,TEAL if wins==2 else CLAY if not wins else MID)
            f.text(265+j*28.8,y+2.5,str(wins)+"/2",7.1,"white","middle",True)
    f.text(220,113,"GPU compares the measured process peaks within each pair.",7.65,MID)
    return f.finish()


def main(check=False):
    data=collect()
    for fn in (speed,corridor,effects,profiles,retention,confirmation,directional,transfer,surface,attribution,resolution,missing,response,boundary,prefetch,spatial_timed,tradeoff,office,cold_clips):
        target=HOME/(fn.__name__+".svg")
        b=fn(data)
        if check:
            assert target.read_bytes()==b, target
        else:
            target.write_bytes(b)
        print(target.name,len(b))


if __name__=="__main__":
    main("--check" in sys.argv)
