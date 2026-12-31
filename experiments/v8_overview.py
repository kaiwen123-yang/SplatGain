"""Read-only v8 queue ledger, optionally rehash all commissioned outputs and timed maps."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

CODE=Path(__file__).resolve().parents[1]
TIMED={"budget","equity","complete","flow","deployment","validation","color_clock","context_clock","prefetch_clock","v9_clock"}
REGISTRY={"ray_learn":(12,1440),"refit":(12,480),"contact_fit":(18,360),"shared_fit":(24,360),
          "residual_fit":(24,480),"joint_pose":(21,480),"contrast_fit":(27,480),
          "v9_partition_train":(12,600)}
RESUMED={"prospective_data":"source_resume","prospective_input":"transfer_input",
         "prospective_maps":"transfer_maps","icl_strong":"icl_strong2","icl_geometry":"icl_geometry2",
         "read_cost":"read_resume","address":"address_sizes"}
ADDRESS_FAILED={"cables_1","cables_2","plant_1","plant_scene_1","sfm_lab_room_2","sfm_garden"}
PAUSED={"1_floor","1_plant","2_pioneer_360"}


def digest(path):
    with path.open("rb")as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def within(root,rel):
    p=root/rel
    if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):
        raise ValueError("expected an ordinary file inside the run")
    return p


@lru_cache(maxsize=None)
def module_hash(commit,name):
    assert re.fullmatch(r"[0-9a-f]{40}",commit) and re.fullmatch(r"experiments[.]v[89]_[a-z0-9_]+",name)
    content=subprocess.check_output(["git","show",commit+":"+name.replace(".","/")+".py"],cwd=CODE)
    return hashlib.sha256(content).hexdigest()


def live():
    r=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],text=True,capture_output=True)
    if r.returncode and not any(v in r.stderr for v in ("no server running","No such file","no sessions")):
        raise RuntimeError("unable to determine tmux activity")
    return {s[4:]for s in r.stdout.splitlines() if s.startswith("sg8-")}


def process_maps(root,name,full):
    from splatgain.v7_stream import checked_stream
    with within(root,"results/"+name+".csv").open()as f:
        rows=list(csv.DictReader(f))
    count={"color_clock":160,"context_clock":192,"prefetch_clock":160,"v9_clock":224}.get(name,64)
    assert len(rows)==count and len({(r["rep"],r["arm"],r["scene"]) for r in rows})==count
    if name=="color_clock":
        assert {x["arm"] for x in rows}=={"go","odds","flat","luma","vector"}
    if name=="v9_clock":
        assert {x["arm"] for x in rows}=={"go","profile","ahead","quick","balanced","original","image"}
    if name=="prefetch_clock":
        assert {x["arm"] for x in rows}=={"go","serial","sparse","ahead","moderate"}
    if name=="context_clock":
        assert {x["arm"] for x in rows}=={"go","mass","vector","context","mild","lean"}
    for r in rows:
        parent=root/name/r["rep"]/r["arm"]
        ix=int(r["position"])
        row=load(parent/"verified.json")[ix]
        assert all(str(row[k])==r[k]for k in ("scene","arm","rep","position","camera","writes","map_id","size"))
        if r["arm"]=="go":
            directory=parent/r["scene"]
            path,=(directory/"goRun/gs/merged").glob("*/point_cloud.ply")
        else:
            directory=parent/f"{ix:04d}"
            path=directory/"field.bin"
            record=load(directory/"result.json")
            assert record["field"]==row["map_id"] and record["camera"]==row["camera"]
            if full:
                assert digest(directory/"seed.sg16")==record["initial"]
                # The canonical digest covers payload bytes. The 16-byte header is checked separately.
                assert checked_stream(directory/"tracker/mav0/coarse.bin",row["writes"])==record["sensor"]
                assert digest(directory/"tracker/registration.csv")==record["registration"]
                if name=="v9_clock" and r["arm"]!="original":
                    revised=directory/"revised/mav0"
                    assert digest(revised/"gt_trajectory.csv")==record["adjusted_camera"]==row["adjusted_camera"]
                    assert digest(revised/"rgb.npy")==record["original_rgb"]
                    assert checked_stream(revised/"coarse.bin",row["writes"])==record["adjusted_sensor"]==row["adjusted_sensor"]
        assert path.stat().st_size==row["size"] and path.resolve().is_relative_to(root)
        if full:
            assert digest(path)==row["map_id"]
            assert digest(directory/"tracker/mav0/gt_trajectory.csv")==row["camera"]
    return len(rows)


def check(root,name,group,full):
    rec=root/"receipts"
    assert set(group)=={"done","failed"} and not group["failed"] and group["done"]
    done=group["done"]
    outputs={}
    jobs=[]
    for task,h in sorted(done.items()):
        f=within(root,f"receipts/{name}_{task}.json")
        assert digest(f)==h
        child=load(f)
        assert child["exit"]==0 and child["end"]>=child["start"] and child["outputs"]
        source=child["inputs"]
        assert all(done[k]==x for k,x in source["upstream"].items())
        log=within(root,"log/"+child["log"])
        assert digest(log)==child["log_sha"]
        if full:
            assert source["source"]==module_hash(child["commit"],source["command"][3])
        for rel,sha in child["outputs"].items():
            assert outputs.setdefault(rel,sha)==sha
        jobs.append(f.stem)
    total=sealed=models=0
    for rel,sha in outputs.items():
        f=within(root,rel)
        n=f.stat().st_size
        assert n>1
        total+=n
        if full:
            assert digest(f)==sha,(name,"output mismatch")
        if f.name=="sealed.json":
            records=load(f)
            assert len(records)==len({r["arm"]for r in records})>0
            for row in records:
                path=f.parent/(row["arm"]+".bin")
                assert outputs[path.relative_to(root).as_posix()]==row["field"]
                assert path.stat().st_size==row["size"]
                sealed+=1
        if f.name=="verified.json" and name in REGISTRY:
            v=load(f)
            assert int(v["step"])==REGISTRY[name][1] and str(v["seed"])==f.parent.name
            assert v["kind"]==f.parent.parent.name
            pairs=(("model.pt","net"),("optimizer.pt","optimizer"))if "optimizer"in v else (
                ("net.pt","net"),("state.pt","state"))
            if name=="v9_partition_train":
                # The optimizer, RNGs and step are stored together in this family.
                pairs=(("model.pt","net"),("state.pt","optimizer"))
            for key,col in pairs:
                assert outputs[(f.parent/key).relative_to(root).as_posix()]==v[col]
            models+=1
    if name in REGISTRY:
        assert models==REGISTRY[name][0]
    timed=process_maps(root,name,full) if name in TIMED else 0
    return dict(children=len(done),outputs=len(outputs),bytes=total,models=models,sealed=sealed,timed=timed),jobs


def overview(root,full,running):
    root=root.resolve(strict=True)
    rec=root/"receipts"
    assert rec.is_dir() and (root/"log").is_dir()
    all_groups={}
    children=set()
    for path in rec.glob("*.json"):
        obj=load(path)
        if isinstance(obj,dict) and "done" in obj:
            all_groups[path.stem]=obj
        elif isinstance(obj,dict) and "outputs" in obj:
            children.add(path.stem)
    exits={p.stem:int(p.read_text())for p in rec.glob("*.exit")}
    logs={p.stem for p in (root/"log").glob("*.out")}
    rows=[]
    for name in sorted(set(all_groups)|set(exits)|logs|running):
        state="active" if name in running else "missing"
        values=dict(children=0,outputs=0,bytes=0,models=0,sealed=0,timed=0)
        if name in exits:
            state="failed"
            if exits[name]==0 and name in all_groups:
                values,done=check(root,name,all_groups[name],full)
                children.difference_update(done)
                state="verified"
            elif exits[name]==0 and name=="rebuild":
                files=[root/"stream_native"/k for k in ("track","seed.so")]
                lines=(root/"log/rebuild.out").read_text().splitlines()
                assert all(any(q.startswith(digest(f)+" ")and q.endswith("/"+f.name)for q in lines) for f in files)
                state="build"
            elif exits[name]!=0:
                if name in all_groups and all_groups[name].get("done"):
                    # Verify the successful components, without mutating the historical failure ledger.
                    values,done=check(root,name,dict(done=all_groups[name]["done"],failed={}),full)
                    children.difference_update(done)
                follow=RESUMED.get(name)
                if exits.get(follow)==0 and follow in all_groups:
                    if name=="address":
                        missing={"read_"+s for s in ADDRESS_FAILED}
                        assert set(all_groups[name]["failed"])==missing==set(all_groups[follow]["done"])
                        assert not missing.intersection(all_groups[name]["done"])and len(all_groups[name]["done"])==44
                        state="dimensions_fixed_then_verified"
                    elif name=="read_cost":
                        assert set(all_groups[name]["done"])=={"cameras"}
                        assert all_groups[name]["failed"]==dict(clock="",**{a:"blocked"for a in (
                            "go","vector","luma","flat","odds")})
                        assert set(all_groups[follow]["done"])=={"records","join","go","vector","luma","flat","odds"}
                        state="empty_stdout_then_verified"
                    elif name=="prospective_data":
                        assert set(all_groups[name]["failed"])==set(all_groups[follow]["done"])==PAUSED
                        assert not set(all_groups[name]["done"])&PAUSED
                        state="interrupted_then_resumed"
                    else:
                        assert name not in all_groups and all_groups[follow]["done"]
                        if name=="icl_strong":
                            failure=(root/"log/icl_strong.out").read_text()
                            assert "ImportError: cannot import name 'SENSORS'" in failure
                            state="import_failed_then_resumed"
                        else:
                            state="blocked_then_resumed"
        rows.append(dict(queue=name,state=state,**values))
    assert rows and all(any(c.startswith(r+"_")for r in running) for c in children), "unassigned child receipt"
    return rows


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="read every declared byte and main source at its recorded commit")
    parser.add_argument("--csv",action="store_true",help="print aggregate counts only")
    parser.add_argument("--strict-history",action="store_true",help="also fail on a documented past interruption")
    args=parser.parse_args()
    root=Path(os.environ["SG_RUN"])
    rows=overview(root,args.full,live())
    failures=sorted((root/"log").glob("*.failure"))
    recovered=set()
    if any(v["state"]=="interrupted_then_resumed"for v in rows):
        for k in PAUSED:
            f,=(root/"log").glob(f"prospective_data_{k}_*.failure")
            record=load(f)
            assert record["exit"]==-2 and record["inputs"]["command"][-2:]==["experiments.v8_prospective",k]
            assert record["log_sha"]==digest(f.with_suffix(".log"))
            recovered.add(f)
    if any(v["state"]=="dimensions_fixed_then_verified"for v in rows):
        for k in ADDRESS_FAILED:
            f,=(root/"log").glob("address_read_"+k+"_*.failure")
            record=load(f)
            assert record["exit"]==1 and record["inputs"]["command"][-3:]==["experiments.v8_address","grade",k]
            assert record["log_sha"]==digest(f.with_suffix(".log"))
            assert "The size of tensor a (640) must match the size of tensor b" in f.with_suffix(".log").read_text()
            recovered.add(f)
    if args.csv:
        writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        for v in rows:
            print(v["queue"],v["state"],*[str(k)+"="+str(val)for k,val in list(v.items())[2:]if val])
        print("mode", "full"if args.full else "metadata",dict(Counter(t["state"]for t in rows)),
              "failure logs",len(failures),"resumed",len(recovered))
        print("sums", {k:sum(v[k] for v in rows) for k in list(rows[0])[2:]})
    if set(failures)-recovered or (args.strict_history and any(v["state"] not in ("active","verified","build")for v in rows))or any(
            v["state"]in ("failed","missing")for v in rows):
        raise SystemExit(1)


if __name__=="__main__":
    main()
