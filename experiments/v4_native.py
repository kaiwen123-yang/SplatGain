"""Run the same large transformer on a new physical catalogue, then reopen each SG16."""
import sys
import subprocess
import struct
import time
from experiments.v4_sources import *
from experiments.v4_queue import run,atomic
from experiments.v4_controls import save
from splatgain.v3x_compact import unpack

BIN=ROOT/"native/sgrev"
FRONT=ROOT/"native/sgtrack"
ARMS={"base":(0,"joint"),"insert":(1,"joint"),"bound":(2,"joint"),"joint":(3,"joint"),
      "late":(4,"joint"),"plain":(3,"plain"),"pool":(3,"pool"),"mute":(3,"mute")}
TAG="native1"
SCENES=TUM+ETH+SCAN


def incoming(s):
    if s in TUM:
        return V3/"shared_front/sources/symmetric/external"/s/"mav0"
    if s in ETH:
        return V3/"second_external/replay/sensor/external"/s/"mav0"
    return V3/"scanner/main/external"/s/"mav0"


def prepare(s,dest):
    f,ref,c,z,K,T,orig=writes(s)
    d=np.rint(5000*np.where((z>=.3)&(z<=8.),z,0)).astype("<u2")
    p=dest/"fine.bin"
    h=hashlib.sha256()
    with p.with_suffix(".part").open("wb") as out:
        out.write(struct.pack("<2I4f",z.shape[2],z.shape[1],K[0,0],K[1,1],K[0,2],K[1,2]))
        for a,b in zip(c,d,strict=True):
            for x in (a,b):
                data=x.tobytes()
                out.write(data)
                h.update(data)
    p.with_suffix(".part").replace(p)
    if s in ETH:
        from experiments.eth_data import sampled
        k=sampled(K,z.shape[1:])[0]
    else:
        k=K.copy()
        k[:2,2]-=1.
        k[:2]/=4.
    return p,h.hexdigest(),k,ref


def weights(kind):
    name="joint" if kind=="mute" else kind
    path=V3/"inference/weights"/("au_"+name+"_11.sgnet")
    meta,=[q for q in read(TABLES/"v3aw/au_weights_11.csv") if q["kind"]==name]
    assert sha(path)==meta["export"]
    return path


def command(source,dst,kind,mode):
    return [BIN,"--input",source,"--out",dst,"--model",weights(kind),"--stride","4","--detail",str(mode),
            "--profile","full","--storage","packed","--policy","mute" if kind=="mute" else "learned"]


def execute(s):
    dest=ROOT/"run"/TAG/s
    dest.mkdir(parents=True,exist_ok=True)
    p,sig,k,ref=prepare(s,dest)
    src=incoming(s)
    camera=sha(src/"gt_trajectory.csv")
    assert camera==ref["camera"]
    rows=[]
    for label,(mode,kind) in ARMS.items():
        out=dest/label
        result=dest/(label+".json")
        if not result.exists():
            args=command(src,out,kind,mode)+["--fine",p,"--intrinsics",",".join(
                    str(float(v))for v in (k[0,0],k[1,1],k[0,2],k[1,2]))]
            start=time.monotonic()
            obj=json.loads(subprocess.check_output(args))
            atomic(result,dict(**obj,wall=time.monotonic()-start,exe=sha(BIN)))
        q=json.loads(result.read_text())
        f=out/"field.sg16"
        assert q["exe"]==sha(BIN) and q["model"]==sha(weights(kind))
        assert q["parameters"]==42653202 and q["messages"]==66 and q["camera"]==camera
        assert q["detail"]==mode and (not mode or q["fine_data"]==sig)
        assert int(q["writes"])==int(ref["writes"]) and q["sensor"]==ref["sensor"]
        assert q["pose_sha"]==sha(out/"poses.f32") and q["map_id"]==sha(f)
        assert q["points"]==len(unpack(f.read_bytes()))
        assert q["ray_hits"]>0 and q["policy"]==("mute" if kind=="mute" else "learned")
        print(s,label,q["points"],q["fine_birth"],q["restricted"],q["active"],round(q["wall"],3))
        rows.append(dict(arm=label,**q))
    for name in ("owner","source","points","fine_birth"):
        assert len({r[name]for r in rows if r["detail"]&1})==1
    assert len({r["restricted"] for r in rows if r["detail"]==3})==1
    atomic(dest/"seal.json",rows)


def measure(s):
    from experiments.v4_read import evaluate
    d=ROOT/"run"/TAG/s
    panel=json.loads((d/"seal.json").read_text())
    assert [r["arm"]for r in panel]==list(ARMS)
    items=[(q["arm"],d/q["arm"]/"field.sg16",q["map_id"])for q in panel]
    rows=evaluate(s,items,d/"views",mode="sensor" if s in ETH else "symmetric" if s in TUM else "main")
    for r,q in zip(rows,panel,strict=True):
        r.update({k:q[k] for k in ("sensor","model","camera","pose_sha","owner","source","action","writes",
                "fine_birth","restricted","old","born","active","shift_mm","exe","detail","fine_data","wall")})
        r["base"]=panel[0]["map_id"]
    save(TAG+"_"+s,rows)


def queue():
    jobs={}
    for s in SCENES:
        jobs["map_"+s]=(set(),"v4_native",["map",s],["run/"+TAG+"/"+s+"/seal.json"])
    required=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(required,"v4_native",["read",s],["results/"+TAG+"_"+s+".csv"])
    run(TAG,jobs,4)


if __name__=="__main__":
    if len(sys.argv)==1:
        queue()
    else:
        {"map":execute,"read":measure}[sys.argv[1]](sys.argv[2])
