"""Read SGTX0001 as data. The public export needs neither PyTorch nor the training machine."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

BASE=Path(__file__).resolve().parents[1]
HEADER=struct.Struct("<8s6I32s32s")
KINDS=("joint","plain","pool","external","pose","ray")
TRAIN={"2_desk","2_xyz","3_long_office_household"}


def read(path):
    with path.open("r",encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok,message):
    if not ok:
        raise ValueError(message)


def registry():
    root=BASE/"results"
    old=read(root/"v3ah/examples.csv")
    rays=read(root/"v3au/inputs.csv")
    check(len(old)==len(rays)==144,"training examples missing")
    check({q["scene"] for q in old}==TRAIN,"unexpected training source")
    for p,q in zip(old,rays):
        check(p["sha"]==q["parent"] and p["scene"]==q["scene"] and p["example"]==q["example"],
              "input and source mismatch")
    results={}
    for family in ("ah","au"):
        fits=read(root/("v3"+family)/"models.csv")
        weights=read(root/"v3aw"/(family+"_weights_11.csv"))
        for t in weights:
            name=family+"_"+t["kind"]+"_11.sgnet"
            check(t["family"]==family and t["seed"]=="11" and name not in results,"unexpected model identity")
            record,=[q for q in fits if q["kind"]==t["kind"] and q["seed"]=="11"]
            check(t["checkpoint"]==record["checkpoint"] and t["parameters_sha"]==record["final"]
                  and t["parameters"]==record["parameters"],"checkpoint and export mismatch")
            check(int(t["channels"])==(29 if family=="ah" else 66),"unexpected channel count")
            results[name]=t
    expected={f"{fam}_{op}_11.sgnet" for fam in ("ah","au") for op in (KINDS[:4] if fam=="ah" else KINDS)}
    check(set(results)==expected and len({q["export"] for q in results.values()})==10,"incomplete model panel")
    return results


def length(channels):
    # Per affine matrix, BF16 weights and FP32 offsets. Normalization uses two FP32 vectors.
    rows=[(70,768),(0,768),(channels,768),(0,768)]
    block=[(0,768),(768,2304),(768,768),(0,768),(768,3072),(3072,768)]
    rows+=6*block+2*[(0,768),(768,9)]
    return (sum((x+1 if x else 2)*y for x,y in rows),
            HEADER.size+sum((2*x+4 if x else 8)*y for x,y in rows))


def inspect(name,data,records=None):
    if records is None:
        records=registry()
    check(name in records,"no export with that name")
    q=records[name]
    check(len(data)==int(q["bytes"]),"unexpected length")
    magic,channels,kind,seed,width,blocks,n,training,identity=HEADER.unpack_from(data)
    check((magic,width,blocks,seed,kind)==(b"SGTX0001",70,6,11,KINDS.index(q["kind"])),"invalid export")
    check(channels==int(q["channels"]) and n==int(q["parameters"]),"incorrect architecture")
    check((n,len(data))==length(channels),"unexpected payload layout")
    check(training.hex()==q["parameters_sha"],"wrong fitted model")
    check(sha256(memoryview(data)[HEADER.size:]).digest()==identity,"payload checksum failed")
    check(sha256(data).hexdigest()==q["export"],"file checksum failed")
    return dict(name=name,bytes=len(data),parameters=n,channels=channels,seed=seed,sha256=q["export"])


def verify_field(folder,model):
    info=json.loads((folder/"mapping.json").read_text(encoding="utf8"))
    raw=(folder/"result/field.sg16").read_bytes()
    camera=(folder/"result/poses.f32").read_bytes()
    check(info["model"]==model["sha256"],"unexpected input weights")
    check(len(raw)==int(info["points"])*16+72==info["output_bytes"],"bad field size")
    check(raw[:8]==b"SGAX16V1" and struct.unpack_from("<Q",raw,8)[0]==info["points"],"bad field header")
    check(sha256(raw[:-32]).digest()==raw[-32:] and sha256(raw).hexdigest()==info["map_id"],"bad field digest")
    check(len(camera)==info["writes"]*64 and sha256(camera).hexdigest()==info["pose_sha"],"bad camera output")
    record=json.loads((folder/"tracking.json").read_text(encoding="utf8"))
    check(record["writes"]==info["writes"] and record["writes"]>0,"tracking and mapping counts differ")
    check(sha256((folder/"input/mav0/gt_trajectory.csv").read_bytes()).hexdigest()==info["camera"],
          "wrong source trajectory")
    return dict(writes=info["writes"],scheduled=record["scheduled"],points=info["points"],map_id=info["map_id"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path,nargs="*")
    parser.add_argument("--result",type=Path)
    args=parser.parse_args()
    records=registry()
    check(args.result is None or len(args.model)==1,"select one model for --result")
    if not args.model:
        for name,q in sorted(records.items()):
            print(q["export"],name)
        return
    for p in args.model:
        check(p.name in records and p.stat().st_size==int(records[p.name]["bytes"]),"unexpected weight file")
        report=inspect(p.name,p.read_bytes(),records)
        if args.result:
            report["result"]=verify_field(args.result,report)
        print(json.dumps(report))


if __name__=="__main__":
    main()
