"""Extract lossless, fixed crops from the public replay. No private or ETH3D pixel input."""
from hashlib import sha256
from pathlib import Path
import os
import csv
import numpy as np
from PIL import Image

ROOT=Path(os.environ["SG_RUN"])
OUT=ROOT/"docs/study/revision/visuals"
TABLE=ROOT/"results"
WORK=ROOT/"film"
# Dark text on paper. Green-gray is in-band, amber is too near, blue too far.
PALETTE=np.array([[225,229,230],[133,75,135],[213,93,42],[42,109,170],[195,222,209]],"u1")


def read(name):
    with (TABLE/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def file(path):
    return sha256(path.read_bytes()).hexdigest()


def montage(rows,crop):
    tiles=[]
    for i,row in enumerate(rows):
        x,y,w,h=crop[i]
        patch=[t[y:y+h,x:x+w,:] for t in row]
        assert all(v.shape==(h,w,3) for v in patch)
        blank=np.full((h,5,3),255,dtype=np.uint8)
        tiles.append(np.concatenate(sum([[t,blank] for t in patch],[])[:-1],axis=1))
    return np.concatenate(sum([[s,np.full((5,s.shape[1],3),255,dtype="u1")] for s in tiles],[])[:-1],axis=0)


def synthetic():
    r,=[v for v in read("reel/synthetic.csv") if v["index"]=="3"]
    template=WORK/"synthetic/move_1/3.npz"
    assert file(template)==r["capture"]
    entries=[]
    with np.load(template,allow_pickle=False) as data:
        truth=data["photo"]
        label=data["distance"].astype("d")
        # Color the true physical foreground separately from background.
        annotated=np.full(truth.shape,[226,232,232],"u1")
        annotated[data["thin"]]=[25,51,67]
        annotated[data["introduced"]]=[42,139,112]
        rows=[[truth],[annotated]]
        for a in ("prior","round","physical"):
            q,=[q for q in read("v3be/simulation.csv") if
                    q["test"]=="move_1" and q["mode"]=="checked" and q["arm"]==a]
            path=ROOT/"sheets/checked/move_1"/(a+"_film.npz")
            assert q["image"]==file(path)
            with np.load(path,allow_pickle=False) as item:
                rgb=item["rgb3"]
                z=item["z3"]
            source=ROOT/"sheets/checked/move_1"/(a+"_views.csv")
            assert file(source)==q["table"]
            with source.open() as f:
                row=list(csv.DictReader(f))[3]
            label_exact=np.rint(label*5000.)/5000.
            err=z.astype("d")-label_exact
            color=np.zeros(z.shape,"u1")
            color[z==0.]=1
            color[(z>0.)&(err<-.1)]=2
            color[(z>0.)&(err>.1)]=3
            color[(z>0.)&(abs(err)<=.1)]=4
            assert int((color==4).sum())==int(row["ok10"])
            assert int(np.square(rgb.astype("i4")-truth).sum(dtype="i8"))==int(row["sse"])
            if a=="prior":
                assert np.array_equal(z,data["checked_repair_depth"])
            rows[0].append(rgb)
            rows[1].append(PALETTE[color])
            entries.append(dict(figure="sheets",condition=a,scene="move_1",index=3,crop="221 138 244 139",
                    pixels=int(row["ok10"]),gain="",loss="",source=q["table"],capture=q["image"]))
    return montage(rows,[(221,138,244,139)]*2),entries


def signed():
    items=read("reel/message.csv")
    rows=[]
    entries=[]
    boxes=[]
    for entry in (min(items,key=lambda r:int(r["net"])),max(items,key=lambda r:int(r["net"]))):
        s,i=entry["scene"],entry["index"]
        source=WORK/f"message/{s}"/(i+".npz")
        assert file(source)==entry["capture"]
        with np.load(source,allow_pickle=False) as f:
            x,y=f["blank_29_code"],f["joint_29_code"]
            assert sha256(f["photo"].tobytes()).hexdigest()==entry["shot"]
            gain=(x!=4)&(y==4)
            loss=(x==4)&(y!=4)
            active=gain|loss
            assert (int(gain.sum()),int(loss.sum()))==(int(entry["gained"]),int(entry["harmed"]))
            w,h=192,144
            counts=np.pad(active.astype("i4").cumsum(0).cumsum(1),((1,0),(1,0)))
            totals=counts[h:,w:]-counts[:-h,w:]-counts[h:,:-w]+counts[:-h,:-w]
            v,u=np.unravel_index(int(totals.argmax()),totals.shape)
            delta=np.full(f["photo"].shape,[233,236,236],"u1")
            delta[gain]=[0,118,94]
            delta[loss]=[198,68,25]
            rows.append([f["photo"],PALETTE[x],PALETTE[y],delta])
            boxes.append((int(u),int(v),w,h))
            entries.append(dict(figure="message",condition="joint_29",scene=s,index=i,
                 crop=" ".join(map(str,boxes[-1])),pixels=entry["joint_29_ok10"],
                 gain=entry["gained"],loss=entry["harmed"],source=entry["joint_29_table"],capture=entry["capture"]))
    return montage(rows,boxes),entries


if __name__=="__main__":
    assert __debug__
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for tag,fn in (("sheets",synthetic),("message",signed)):
        pixels,logs=fn()
        dest=OUT/(tag+".png")
        Image.fromarray(pixels).save(dest,optimize=True)
        data=np.asarray(Image.open(dest))
        assert np.array_equal(data,pixels)
        records.extend([dict(**x,output=file(dest)) for x in logs])
        print(tag,pixels.shape,file(dest))
    with (OUT/"samples.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
