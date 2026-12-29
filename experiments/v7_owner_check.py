"""Audit source identity, supervision separation, training schedules and inner validation counts."""
import argparse
import json
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,sha,verify_group,TRIALS

INNER=("cubicle_frame","kitchen_mantis","office_ship","outdoor_mouse")
KINDS=("joint","pooled","outer","both","independent","disordered")
MODES=("real","motion","mixed")


def sources(d,root):
    files=read(d/"collection.csv")
    missing,=read(d/"collection_missing.csv")
    assert missing["scene"]=="lobby_pterodactyl"and missing["reason"]=="intrinsics_not_present"
    src={t["scene"]:t for t in files}
    assert len(src)==len(files)==35 and sum(int(v["count"])for v in files)==2754
    assert not set(INNER)-set(src)
    for key in (0,1):
        groups=[{t["scene"].split("_")[key]for t in files if t["split"]==name}for name in ("train","held")]
        assert not groups[0]&groups[1]
    for part,n in (("train",24),("held",11)):
        if root:
            from experiments.v7_collection import verify
            verify_group(root,"object_"+part,n*(2 if part=="train"else 3))
            verify_group(root,"windows_"+part,6)
        base="object_"+part
        inp={t["scene"]:t for t in read(d/(base+"_inputs.csv"))}
        fields={t["scene"]:t for t in read(d/(base+"_features.csv"))}
        assert set(inp)==set(fields)=={s for s in src if src[s]["split"]==part}and len(inp)==n
        windows=read(d/("windows_"+part+".csv"))
        assert len(windows)==n*(3 if part=="train"else 1)
        assert len({(r["scene"],r["variant"])for r in windows})==len(windows)
        for s,v in inp.items():
            assert all(v[k]==value for k,value in src[s].items())
            assert v["writes"]==v["planned"]=="18"and v["queries"]=="6"and v["provided"]=="1"
            assert v["offset"]=="0"and v["count"]==("90"if part=="train"else "54")
            f=fields[s]
            assert int(f["candidate"])==sum(int(f[k])for k in ("seed","front","rear","holes"))
            assert f["model"]==read(d/"inference.csv")[0]["sha256"]
            if root:
                assert {k:str(x)for k,x in verify(s).items()}==src[s]
                p=root/"object_study"
                assert sha(p/"inputs"/s/"seed.sg16")==v["initial"]
                assert sha(p/"inputs"/s/"seal.json")==f["source"]
                for name in ("protected.sgx","candidate.sgx","field.pt","evidence.pt"):
                    assert sha(p/"features"/s/name)==f[name.split(".")[0]+"_sha"]
        for r in windows:
            s=r["scene"]
            assert s in inp and r["variant"]in (MODES if part=="train"else ("real",))
            assert (r["teacher"]=="none")==(part=="held")
            assert r["source"]==fields[s]["field_sha"]and r["writes"]=="18"and r["windows"]=="40"
            assert 0<=int(r["hits"])<=int(r["legal"])<=int(r["tokens"])==18*40*256
            if part=="train":
                assert sum(int(r[f"class{i}"])for i in range(4))<=int(r["tokens"])
                if r["variant"]=="real":
                    assert r["class1"]=="0"
            if root:
                folder=root/"object_study/bundles"/s/r["variant"]
                assert sha(folder/"observed.pt")==r["observed"]
                if part=="held":
                    assert not (folder/"teacher.pt").exists()
                else:
                    assert sha(folder/"teacher.pt")==r["teacher"]
        print(part,len(inp),sum(int(v["size"])for v in inp.values()),len(windows),sum(int(t["tokens"])for t in windows))
    go=read(d/"object_held_external.csv")
    assert len(go)==11 and {v["scene"]for v in go}==set(inp)
    for t in go:
        ref=inp[t["scene"]]
        assert t["sensor"]==ref["sensor"]and t["camera"]==ref["camera"]
        if t["valid"]=="1":
            assert t["writes"]==t["paired"]==t["keyframes"]=="18"and t["status"]=="0"and t["exact"]=="1"
            assert max(float(t["max_rad"]),float(t["max_m"]))<1.e-6
            if root:
                from experiments.v7_scanbank import artifact
                assert sha(artifact(t["scene"]))==t["field"]
    print("external valid",sum(int(v["valid"])for v in go))


def training(d,root,group):
    local=group.endswith("_local")
    optical=group.startswith("comp_")
    causal=group.startswith("rest_")
    active=("joint","pooled","outer","both","features","noexchange")if optical else KINDS
    if causal:
        active=("joint","pooled","outer","both","detached","untaught")
    kinds=("local",)if local else active
    episodes=read(d/(group+"_models.csv"))
    actual={(v["kind"],int(v["seed"])):v for v in episodes}
    assert len(episodes)==len(actual)==len(kinds)*3
    scores=read(d/(group+"_validation.csv"))
    idx={(r["kind"],int(r["seed"]),int(r["step"]),r["scene"],r["variant"]):r for r in scores}
    assert len(idx)==len(scores)==len(episodes)*48
    if root:
        verify_group(root,group,len(episodes))
    for j in TRIALS:
        for name in ("schedule","prior","start"):
            assert len({actual[k,j][name]for k in kinds})==1
        for k in kinds:
            rec=actual[k,j]
            counts=("274202","43627918") if optical else ("170774","43185858")
            if causal:
                counts=("278314","43853726")
            assert rec["steps"]=="9600" and rec["parameters"]==counts[int(not local)]
            if root:
                if causal:
                    from experiments.v7_restoration import verify
                elif optical:
                    from experiments.v7_competition import verify
                else:
                    from experiments.v7_owner import verify
                r,table=verify(k,j)
                assert {p:str(v)for p,v in r.items()}==rec
                assert [{p:str(v)for p,v in x.items()}for x in table]==[x for x in scores if x["kind"]==k and int(x["seed"])==j]
            for n in range(2400,9601,2400):
                for s in INNER:
                    for v in MODES:
                        row=idx[k,j,n,s,v]
                        assert sum(int(row[x])for x in ("tp","tn","fp","fn"))<=184320
                        for i in range(4):
                            truth=sum(int(row[f"n{i}{a}"])for a in range(4))
                            assert truth==sum(int(idx[kinds[0],11,2400,s,v][f"n{i}{a}"])for a in range(4))
    print(group,len(episodes),len(scores),"steps",sum(int(t["steps"])for t in episodes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("inputs","owner_fit","owner_local","comp_fit","comp_local","rest_fit","rest_local"),required=True)
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    d=root/"results" if root else PUBLIC
    if a.part=="inputs":
        sources(d,root)
    else:
        training(d,root,a.part)
