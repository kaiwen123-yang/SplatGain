"""Two whole traversals in, disjoint third out. Publish aggregate counts only."""
from collections import Counter
import struct
import subprocess
import sys
from pathlib import Path
from scipy.spatial.transform import Rotation
from experiments.v4_native import command
from experiments.v4_sources import *
from experiments.v4_queue import run,atomic
from experiments.v4_controls import save

HOME=ROOT/"corridor"
ARMS={"base":(0,"joint"),"joint":(3,"joint"),"plain":(3,"plain"),"mute":(3,"mute")}


def prepare(n):
    with legacy():
        from experiments.v3bf_scan import private
        from experiments.v3j_protocol import lap,queries
        root=HOME/str(n)
        src=root/"mav0"
        frames=[]
        ids=[]
        for i,c,z,K,T in private(str(n)):
            if i%32:
                continue
            assert lap(i) not in (n,0) and i not in queries(n)
            frames.append((i,c,z,T))
            ids.append(i)
    assert 7<=len(frames)<=256 and all(a<b for a,b in zip(ids,ids[1:]))
    assert {lap(i)for i in ids}=={1,2,3}-{n}
    if n==3:
        assert max(ids)<min(queries(3))
    h=hashlib.sha256()
    for name in ("rgb0","depth0"):
        (src/name/"data").mkdir(parents=True,exist_ok=True)
    pose=["timestamp,px,py,pz,qx,qy,qz,qw"]
    schedule=["#timestamp [ns],filename"]
    with (src/"fine.bin").open("wb") as f:
        f.write(struct.pack("<2I4f",640,480,K[0,0],K[1,1],K[0,2],K[1,2]))
        for i,c,z,T in frames:
            d=np.rint(z*5000).astype("<u2")
            assert z.max()<=8.01 and np.allclose(T[3],[0,0,0,1])
            f.write(c.tobytes());f.write(d.tobytes())
            color=c[1::4,1::4].copy()
            depth=d[1::4,1::4].copy()
            name=f"{i:06d}.png"
            assert cv2.imwrite(str(src/"rgb0/data"/name),color[:,:,::-1])
            assert cv2.imwrite(str(src/"depth0/data"/name),depth)
            # Monotone labels for already registered frames. No motion integration.
            schedule.append(f"{i+1},{name}")
            pose.append(",".join(map(str,[i+1,*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()])))
            h.update(color.tobytes()+depth.tobytes())
    for folder in ("depth0","rgb0"):
        (src/folder/"data.csv").write_text("\n".join(schedule)+"\n")
    (src/"gt_trajectory.csv").write_text("\n".join(pose)+"\n")
    k=K.copy()
    k[:2,2]-=1.
    k[:2]/=4.
    atomic(root/"inputs.json",dict(writes=len(ids),sensor=h.hexdigest(),camera=sha(src/"gt_trajectory.csv"),
                  fine=sha(src/"fine.bin"),K=[k[0,0],k[1,1],k[0,2],k[1,2]]))


def build(n):
    d=HOME/str(n)
    src=d/"mav0"
    info=json.loads((d/"inputs.json").read_text())
    assert sha(src/"fine.bin")==info["fine"]
    maps={}
    for arm,(mode,kind) in ARMS.items():
        path=d/(arm+".json")
        if not path.is_file():
            args=command(src,d/arm,kind,mode)+["--intrinsics",",".join(map(str,info["K"]))]
            out=json.loads(subprocess.check_output(args))
            atomic(path,out)
        q=json.loads(path.read_text())
        assert q["map_id"]==sha(d/arm/"field.sg16")
        assert all(q[k]==info[k]for k in ("sensor","writes","camera"))
        assert q["messages"]==66 and q["detail"]==mode
        maps[arm]=q
    for replaced in (0,1):
        assert len({maps[a]["owner"] for a,(mode,_) in ARMS.items() if mode&1==replaced})==1
    atomic(d/"sealed.json",maps)


def score(n):
    import torch
    torch.set_num_threads(1)
    preload()
    with legacy():
        from experiments.v3ai_score import (refs,measurement,support,compare,transitions,
                 metric,fill,ssim,counts,context,COR,value)
        from experiments.eth_maps import draw,planes
        from splatgain.v3x_compact import unpack
        from experiments.v3j_protocol import lap
        meta,main,clock,K,X,order=refs(n)
    net=metric()
    raw=COR/"indoor_check_1219/reference"
    d=HOME/str(n)
    sealed=json.loads((d/"sealed.json").read_text())
    fields={}
    records={k:[] for k in ARMS}
    pending={k:[] for k in ARMS}
    for arm in ARMS:
        model=d/arm/"field.sg16"
        assert sha(model)==sealed[arm]["map_id"]
        fields[arm]=planes(torch.from_numpy(unpack(model.read_bytes())).cuda())
    missing=0
    with torch.inference_mode():
        for j,i in enumerate(order):
            assert lap(i)==n and int(clock[j]["index"])==i
            rgb=measurement(raw/str(i),(480,640,3),"u1")
            img=measurement(raw/f"{i}.depth",(480,640),"<u2")
            geo=support(img)
            gt=img.astype("d")*.001
            ctx=context(gt)
            ok=np.isfinite(X[i]).all()
            missing+=int(not ok)
            for arm in ARMS:
                c,z=draw(fields[arm],X[i],K,gt.shape) if ok else (np.zeros_like(rgb),np.zeros_like(gt))
                if arm=="base":
                    base=z[geo[0]].copy()
                tri=counts(gt,z,ctx,relaxed=False)
                row=compare(geo,z,z)[0]["sg"]
                assert row["valid"]==tri["valid"]==int(clock[j]["valid"])
                assert row["ok10"]==tri["ok10"]
                stats=transitions(base,z[geo[0]],geo[1])
                records[arm].append(dict(index=i,**row,**stats,**{k:v for k,v in tri.items()if k.startswith("r")},
                    channels=c.size,sse=int(np.square(rgb.astype("i4")-c).sum(dtype="i8")),
                    ssim=ssim(rgb.astype("f")/255,c.astype("f")/255)))
                pending[arm].append((rgb,c))
                if len(pending[arm])==6:
                    fill(net,pending[arm],records[arm])
            if j%50==0:
                print(n,j,len(order))
        assert missing==int(main["missing"])
        out=[]
        for arm in ARMS:
            if pending[arm]:
                fill(net,pending[arm],records[arm])
            r=value(records[arm])
            assert len(records[arm])==len(order) and r["net"]==r["gained"]-r["harmed"]
            out.append(dict(fold=n,arm=arm,writes=sealed[arm]["writes"],absent=missing,**r))
        save("corridor_"+str(n),out)


def queue():
    jobs={}
    for i in ("1","2","3"):
        jobs["prep"+i]=(set(),"v4_corridor",["prep",i],["corridor/"+i+"/inputs.json"])
        jobs["build"+i]=({"prep"+i},"v4_corridor",["build",i],["corridor/"+i+"/sealed.json"])
    for i in ("1","2","3"):
        jobs["eval"+i]=({"build1","build2","build3"},"v4_corridor",["score",i],["results/corridor_"+i+".csv"])
    run("corridor",jobs,3)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if len(sys.argv)==1:
        queue()
    else:
        {"prep":prepare,"build":build,"score":score}[sys.argv[1]](int(sys.argv[2]))
