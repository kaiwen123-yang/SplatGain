"""Read a retained TUM image only after map outputs are frozen. The crops do not enter the solver."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
from experiments.v3bf_support import groups,stats,measurements,TARGET
from experiments.v3bj_surface import cameras,TRACKS_USED,OUT,PARENTS,ROOT,publish,read,digest


def corrected(q,collection):
    R=Rotation.from_matrix(collection[:,:3,:3]).mean().as_matrix()
    c=collection[:,:3,:3]@q.center+collection[:,:3,3]
    return replace(q,basis=R@q.basis,center=c.mean(axis=0))


def check_patches(choices,market,queries):
    families={a:groups(a) for a in PARENTS}
    records=[]
    images={}
    for clock,(ids,T,change) in choices.items():
        positions={v:k for k,v in enumerate(ids)}
        for a,tracks in families.items():
            for j,(q,members) in enumerate(tracks):
                sel=change[[positions[i] for i in sorted(members)]]
                now=q if clock=="raw" else corrected(q,sel)
                if market is not None:
                    d,=[r for r in market if (r["system"],r["clock"],int(r["group"]))==(a,clock,j)]
                    assert abs(1000.*np.linalg.norm(now.center-q.center)-float(d["shift_mm"]))<1.e-7
                cnt=Counter()
                for i,P,K,z,rgb in queries:
                    result=stats(now,P,K,z,rgb)
                    if result is None:
                        continue
                    row,sample=result
                    cnt.update(row)
                    cnt["views"]+=1
                    if a=="compact" and i==(359 if j==0 else 39):
                        p=(now.center-P[:3,3])@P[:3,:3]
                        xy=K.diagonal()[:2]*p[:2]/p[2]+K[:2,2]
                        images[j,clock]=dict(img=Image.fromarray(sample),xy=xy,row=row)
                records.append(dict(system=a,clock=clock,group=j,**cnt))
    return records,images


def board(images,clocks,output):
    # Each image is the unresampled 246 x 188 sensor crop followed by the class map.
    a=Image.new("RGB",(1080,606),"#F8FAFC")
    ink="#152A3E"
    sub="#38526B"
    draw=ImageDraw.Draw(a)
    def label(x,y,txt,sz,bold=0,color=ink):
        font=ImageFont.truetype("DejaVuSans"+("-Bold" if bold else "")+".ttf",sz)
        draw.text((x,y),txt,fill=color,font=font,anchor="lt")
        assert draw.textbbox((x,y),txt,font=font,anchor="lt")[2]<=1076
    label(22,16,"One candidate, two camera frames",25,1)
    label(22,53,"TUM fr1/room   •   compact map   •   red dashes mark the fitted boundaries",16,0,sub)
    for k,(caption,description,key) in enumerate(clocks):
        x=22+263*k
        label(x,88,caption,16,1)
        label(x,111,description,14,0,sub)
        if key=="fit":
            tile=Image.open(TARGET/"compact_0_fit.png").convert("RGB")
            info,=[q for q in read(TARGET/"sensor.csv") if (q["index"],q["system"],q["group"])==("368","compact","0")]
        else:
            tile,info=images[0,key]["img"],images[0,key]["row"]
        assert tile.size==(246,376)
        a.paste(tile,(x,137))
        label(x,526,f'{int(info["center_support"]):,} / {int(info["center_valid"]):,} on the strip',15,1)
    for x,col,desc in ((22,"#59C9AA","Within 10 cm"),(211,"#549CE4","Depth farther"),(398,"#EB8047","Depth nearer")):
        draw.rectangle((x,555,x+12,567),fill=col)
        label(x+20,554,desc,15)
    label(604,554,"Red borders and depth masks are computed.",15,0,sub)
    label(22,581,"Crops recentered on the projection. RGB © J. Sturm et al., TUM RGB-D Benchmark, CC BY 4.0. Overlays by SplatGain.",13,0,sub)
    a.save(output)


def run():
    maps=read(OUT/"maps.csv")
    assert len(maps)==len(read(OUT/"scores.csv"))==112
    marks=read(OUT/"edits.csv")
    clocks={k:cameras(k) for k in TRACKS_USED}
    goal=clocks["reference"][1]
    rows=[]
    for k,(idx,T,d) in clocks.items():
        h=sha256(T.astype("<f8").tobytes()).hexdigest()
        assert {v["track"] for v in maps if v["clock"]==k}=={h}
        residual=np.linalg.solve(goal,T)
        disp=np.linalg.norm(residual[:,:3,3],axis=1)
        angle=np.degrees(Rotation.from_matrix(residual[:,:3,:3]).magnitude())
        rows.append(dict(clock=k,writes=len(idx),track=h,position_rms_mm=1000.*np.sqrt(np.mean(disp**2)),
                  position_p90_mm=1000.*np.percentile(disp,90),angle_rms_deg=np.sqrt(np.mean(angle**2))))
    q=list(measurements("held"))
    assert len(q)==33
    records,images=check_patches(clocks,marks,q)
    for r in records:
        ex=images[int(r["group"]),r["clock"]]
        d=ex["xy"]-images[int(r["group"]),"raw"]["xy"]
        r.update(example_on_compact=359 if r["group"]==0 else 39,dx_compact_px=d[0],dy_compact_px=d[1])
        if r["clock"]=="raw":
            tag,=[x for x in read(OUT.parent/"v3bf/support.csv") if x["system"]==r["system"]
               and int(x["group"])==r["group"] and x["kind"]=="held"]
            assert all(int(tag[k])==int(r[k]) for k in ("center_valid","center_support","center_clear","views"))
    publish(OUT,"tracks",rows)
    publish(OUT,"projection",records)
    board(images,[("Fitting frame 368","Tracker pose","fit"),("Held frame 359","Original estimate","raw"),
                  ("Held frame 359","Smoothed estimate","smooth"),
                  ("Held frame 359","Reference writes only","reference")],OUT/"room.png")
    print(len(records),digest(OUT/"room.png"),flush=True)


if __name__=="__main__":
    assert __debug__
    run()
