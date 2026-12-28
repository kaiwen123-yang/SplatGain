"""Post-hoc correction: render a complement before authorizing a width change."""
from experiments.v4_sources import *
from experiments.v4_native import command,incoming,SCENES
from experiments.v4_queue import run,atomic
from experiments.v4_controls import save
from experiments import v4_corridor as private
import subprocess
import sys

HOME=ROOT/"guarded"
BIN=HOME/"lean"
ARMS={"guard":"joint","simple":"plain"}
LAPS=("1","2","3")


def build(s):
    d=HOME/s
    d.mkdir(parents=True,exist_ok=True)
    if s in LAPS:
        old=private.HOME/s
        prev=json.loads((old/"sealed.json").read_text())
        meta=json.loads((old/"inputs.json").read_text())
        k=meta["K"]
        src=old/"mav0"
        fine=src/"fine.bin"
        assert sha(fine)==meta["fine"]
        if not (d/"base").exists():
            (d/"base").symlink_to(old/"base",target_is_directory=True)
        assert (d/"base").samefile(old/"base")
    else:
        old=ROOT/"run/native1"/s
        prev={q["arm"]:q for q in json.loads((old/"seal.json").read_text())}
        src=incoming(s)
        fine=old/"fine.bin"
        import struct
        with fine.open("rb") as f:
            w,h,fx,fy,cx,cy=struct.unpack("<2I4f",f.read(24))
        if s in ETH:
            with eth(s) as (v,api):
                K=v.low_K
        else:
            _,_,_,_,K,_,_=writes(s)
            K=K.copy()
            K[:2,2]-=1.
            K[:2]/=4
        k=(K[0,0],K[1,1],K[0,2],K[1,2])
    block={"base":prev["base"]}
    for arm,kind in ARMS.items():
        path=d/(arm+".json")
        if not path.exists():
            cmd=command(src,d/arm,kind,5)+["--fine",fine,"--intrinsics",",".join(map(str,k))]
            cmd[0]=BIN
            q=json.loads(subprocess.check_output(cmd))
            atomic(path,dict(**q,exe=sha(BIN)))
        q=json.loads(path.read_text())
        assert q["exe"]==sha(BIN)
        ref=prev[kind]
        for key in ("model","sensor","camera","source","owner","points","writes","fine_birth","fine_data"):
            assert q[key]==ref[key],(s,arm,key)
        assert q["restricted"]<=ref["restricted"] and q["detail"]==5
        assert sha(d/arm/"field.sg16")==q["map_id"] and sha(d/arm/"poses.f32")==q["pose_sha"]
        block[arm]=q
        print(s,arm,q["restricted"],ref["restricted"])
    atomic(d/"sealed.json",block)


def score(s):
    d=HOME/s
    info=json.loads((d/"sealed.json").read_text())
    if s in LAPS:
        def output(_,rows):
            ref,=[q for q in read(ROOT/"results/holdout.csv")if q["fold"]==s and q["arm"]=="base"]
            for key in ref:
                if key=="arm":
                    continue
                assert abs(float(rows[0][key])-float(ref[key]))<1.e-8
            save("protected_"+s,[{k:q[k] for k in ref}for q in rows])
        with patch.multiple(private,HOME=HOME,ARMS={"base":0,**ARMS},save=output):
            private.score(int(s))
    else:
        from experiments.v4_read import evaluate
        items=[(a,d/a/"field.sg16",info[a]["map_id"])for a in ARMS]
        rows=evaluate(s,items,d/"views",mode="sensor" if s in ETH else "main" if s in SCAN else "symmetric")
        ref,=[r for r in read(ROOT/"results/native1.csv")if r["scene"]==s and r["arm"]=="joint"]
        for q in rows:
            for k in ("views","valid","queries","points","size"):
                assert str(q[k])==ref[k]
            a=info[q["arm"]]
            q.update(restricted=a["restricted"],previous=ref["restricted"],
                     action=a["action"],model=a["model"],source=a["source"],exe=a["exe"])
        save("guard_"+s,rows)


def queue():
    from experiments.v4_audit import merge
    jobs={}
    for s in LAPS+SCENES:
        jobs["field_"+s]=(set(),"v4_guard",["build",s],["guarded/"+s+"/sealed.json"])
    seals=set(jobs)
    for s in LAPS+SCENES:
        file=("protected_" if s in LAPS else "guard_")+s+".csv"
        jobs["score_"+s]=(seals,"v4_guard",["score",s],["results/"+file])
    run("guarded",jobs,5)
    for kind in ("guard","protected"):
        merge(ROOT/"results",kind)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        {"build":build,"score":score}[sys.argv[1]](sys.argv[2])
    else:
        queue()
