"""Budgeted old-field edits with compact, direction-dependent birth shapes."""
from pathlib import Path
from unittest.mock import patch as scope
from hashlib import sha256
import sys
import cv2
import numpy as np
from experiments import v3bu_sweep as parent
from experiments.v3bu_sweep import (site,expose,system,digest,read,publish,choose,observe,unpack,
                                     VIEW,PANEL,DEV,HEADER,METRICS)
from splatgain.v3bu_radius import patch
from splatgain.v3bu_guard import incidence,measure
from splatgain.v3bv_liability import losses,decision,combine,elongated,mass

ROOT=parent.ROOT.parent/"liability"
OUT=parent.OUT.parent/"v3bv"
STYLES=("round","line","across")
RULES=("add","flank","alone","paired","strong","quarter","four","all")
ORDER=("center_prior",*(s+"_"+k for s in STYLES for k in RULES),"line_without_birth")
assert len(ORDER)==26


def build(m,s):
    ledger=read(parent.OUT/"maps.csv")
    before,=[q for q in ledger if (q["mode"],q["scene"],q["arm"])==(m,s,"center_add")]
    source,where,key=site(m,s)
    rgb,z,K,initial,meta,full=expose(s,where)
    assert full==before["full"] and meta["sensor"]==before["sensor"]
    path=where/"au4/return/poses.f32"
    assert digest(path)==before["poses"]
    T=np.fromfile(path,"<f4").reshape(-1,4,4).astype("d")
    raw=system.artifact(where/"au4","au4").read_bytes()
    assert sha256(raw).hexdigest()==before["source"]
    frozen=parent.ROOT/m/s/before["alias"]/"field.sg16"
    assert digest(frozen)==before["field"]
    seed=frozen.read_bytes()
    original=unpack(raw)
    detected=observe(z.astype("f")*.0002,K,T)
    box=np.array(HEADER.unpack_from(raw)[2:]).reshape(2,3)
    ok=((detected.xyz>=box[0])&(detected.xyz<=box[1])).all(1)
    open_slots=np.flatnonzero(original[:,10]==0.)
    accepted,_,_=choose(detected.select(ok),len(open_slots))
    take=open_slots[:len(accepted)]
    assert len(take)==int(before["used"])
    assert sha256(accepted.xyz.tobytes()+take.tobytes()).hexdigest()==before["placement"]
    assert np.array_equal(np.flatnonzero((original[:,10]==0.)&(unpack(seed)[:,10]>0.)),take)
    root=ROOT/m/s
    root.mkdir(exist_ok=True,parents=True)
    common=dict(scene=s,mode=m,original=before["source"],poses=before["poses"],sensor=before["sensor"],
       full=before["full"],placement=before["placement"],proposed=len(take),bytes=len(raw),points=len(original))
    rows=[]
    hashes={}
    def offer(data,band,action,cost,grant,cap,utility,upper):
        label=band+"_"+action
        h=sha256(data).hexdigest()
        stored=hashes.setdefault(h,label)
        d=root/stored
        d.mkdir(exist_ok=True)
        p=d/"field.sg16"
        if not p.exists():
            if h==before["source"]:
                p.symlink_to(system.artifact(where/"au4","au4"))
            elif h==before["field"]:
                p.symlink_to(frozen)
            else:
                p.write_bytes(data)
        assert digest(p)==h and len(data)==len(raw)
        result=unpack(data)
        active=original[:,10]>0.
        assert np.array_equal(original[active,:7],result[active,:7])
        assert np.array_equal(original[active,11:],result[active,11:])
        new=(~active)&(result[:,10]>0.)
        assert int(new.sum())==(0 if label in ("center_prior","line_without_birth") else len(take))
        rows.append(dict(**common,arm=label,band=band,action=action,alias=stored,field=h,
              changed=int(((original[:,7]!=result[:,7])&active).sum()),
              disabled=int((active&(result[:,10]==0.)).sum()),added=int(new.sum()),
              old_mass_removed=cost,grant=grant,scale=cap,linear=utility,
              relaxation=upper if upper is not None else ""))
    offer(raw,"center","prior",0.,0.,0.,0.,0.)
    pending=None
    for style in STYLES:
        g=seed if style=="round" else elongated(seed,accepted,take,T,K,style=="across")
        data=unpack(g)
        edge=incidence(data,accepted,T,K)
        limits=edge.limit.copy()
        limits[take]=1.
        target=patch(g,limits)
        after=unpack(target)
        account=losses(data,after,accepted,take,edge,T,K)
        assert np.all(account.price[take]==0.) and account.budget>0.
        for rule in RULES:
            ids,credit,ceiling,scale=decision(account,rule)
            expended=float(account.price[ids].sum())
            if rule!="all":
                assert expended<=account.budget*scale+1.e-10 and credit<=ceiling+1.e-10
            result=combine(g,target,ids)
            offer(result,style,rule,expended,account.budget,scale,credit,ceiling)
            if style=="line" and rule=="paired":
                pending=(ids,result,expended,account.budget,scale,credit,ceiling)
        print(m,s,style,len(take),round(account.budget,6),flush=True)
    ids,result,cost,given,scale,credit,ceiling=pending
    # The chosen rows belong to previously occupied Gaussians. Restore ALL new slots.
    data=bytearray(raw[:-32])
    for j in ids:
        offset=40+16*int(j)
        assert original[j,10]>0.
        data[offset:offset+16]=result[offset:offset+16]
    offer(bytes(data)+sha256(data).digest(),"line","without_birth",cost,given,scale,credit,ceiling)
    assert tuple(q["arm"] for q in rows)==ORDER
    publish(root,"sealed",rows)


def close():
    rows=[]
    for m,s in PANEL:
        q=read(ROOT/m/s/"sealed.csv")
        assert tuple(r["arm"] for r in q)==ORDER
        for r in q:
            assert r["field"]==digest(ROOT/m/s/r["alias"]/"field.sg16")
        rows.extend(q)
    assert len(rows)==416
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"maps",rows)
    print("sealed",len(rows),sum(r["alias"]==r["arm"] for r in rows),flush=True)


def score(cmd,options):
    with scope.multiple(parent,ROOT=ROOT,OUT=OUT,ORDER=ORDER):
        if cmd=="score":
            parent.score(*options)
        elif cmd=="collect":
            parent.collect()
        else:
            raise ValueError(cmd)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    cmd,*args=sys.argv[1:]
    if cmd=="close":
        close()
    elif cmd=="build":
        assert tuple(args) in PANEL
        build(*args)
    else:
        score(cmd,args)
