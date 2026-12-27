"""Replay CPU double-precision Schur equations from the raw native factors, excluding test images."""
import json
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from experiments.v3aw_weights import ROOT,OUT,publish,digest
from experiments.v3aq_delivery import TRACKS,ingest
from splatgain.v3ae_factors import assemble,parameterize,STEP
from splatgain.v3ah_choices import prepare,relax,options,energies,conditional
from splatgain.v3x_compact import unpack


def relative(x,y):
    return float((x-y).norm()/y.norm().clamp_min(1.e-15))


def audit(path,record,input_folder):
    raw,observations=ingest(input_folder)
    assert all(record[k]==v for k,v in observations.items())
    n,old,points=record["writes"],record["old"],record["points"]
    size=n*192
    m=6*(n-1)
    def array(name,*shape,dtype="<f4"):
        return np.fromfile(path/(name+".bin"),dtype=dtype).reshape(*shape)
    def tensor(name,*shape):
        return torch.from_numpy(array(name,*shape)).double()
    ids=array("owner",points,dtype="<i4")
    pix=array("pixels",points,dtype="<i4")
    g=array("initial",points,11).astype(float)
    moved=array("moved",points,11).astype(float)
    assert np.all(ids[:old]%2==0) and np.all(ids[old:]%2==1)
    assert len(np.unique(pix))==points
    y,x=pix%19200//160,pix%160
    assert np.array_equal(ids//2,pix//19200*192+(y//10)*16+x//10)
    assert digest(path/"owner.bin")==record["owner"] and digest(path/"pixels.bin")==record["source"]
    assert digest(path/"field.sg16")==record["map_id"] and digest(path/"poses.f32")==record["pose_sha"]
    counts=torch.from_numpy(np.bincount(ids,minlength=2*size))
    assert np.array_equal(counts.numpy(),array("counts",size*2,dtype="<i4"))
    original=assemble(tensor("pairs",n,n,27),tensor("edits",n,n,384,8))
    b=prepare(original,counts>0)
    mat=parameterize(original)
    L=tensor("chol",m,m).T.tril()
    white=tensor("white",2*size,m)
    local=tensor("local",size,8)
    advance=tensor("twist",6*n)
    action=tensor("action",size,2)
    prior=tensor("first",size,9)
    final=tensor("last",size,9)
    message=tensor("messages",size,record["messages"])
    terms=mat.f[6:]-mat.U[:,6:].T@action.flatten()
    direct=torch.linalg.solve(mat.H[6:,6:],terms)
    errors=dict(lower=relative(L,b.chol),cholesky=relative(L@L.T,mat.H[6:,6:]),
                right=relative(tensor("right",m),b.right),white=relative(white,b.white),
                unwhite=relative(white@L.T,mat.U[:,6:]),diag=relative(local[:,:2],b.diag),
                drive=relative(local[:,2:4],b.direct),own=relative(local[:,4:7],b.local[:,[0,0,1],[0,1,1]]),
                solved=relative(advance[6:],direct),residual=relative(mat.H[6:,6:]@advance[6:],terms))
    active,allowed=options(b)
    mode="sequential" if record["messages"]==29 and record["kind"]==1 else "joint"
    a,_,p,e0=relax(b,torch.zeros_like(b.direct),prior,active,allowed,.4,mode)
    reaction=energies(b,a,active,mode)
    response=(reaction-reaction[:,:1])/(.05*b.diag.sum(-1,keepdim=True)+.25)-e0
    if record["messages"]==66 and record["kind"] in (1,5):
        response.zero_()
    base=torch.cat((p,a,e0.asinh(),(response*32.).asinh()),1)
    if record["policy"]=="mute" or record["kind"]==3:
        base.zero_()
    errors["message"]=relative(message[:,:29],base)
    errors["posterior"]=relative(tensor("posterior",size,9),p)
    _,res=conditional(b,a)
    errors["feedback"]=relative(tensor("drive",size,2),res-b.direct)
    if record["messages"]==66:
        final+=6.*tensor("price",size,9)
    _,scores,_,_=relax(b,a,prior+final,active,allowed,.4,"joint")
    difficulty=scores.topk(2).values
    gap=difficulty[:,0]-difficulty[:,1]
    hard=active[scores.argmax(1)]
    unequal=(abs(action-hard)>1.e-6).any(1)
    stats=dict(different_decisions=int(unequal.sum()),
               largest_gap=float(gap[unequal].max()) if unequal.any() else 0.,
               close_margin=int((gap<.03).sum()))
    nominal=tensor("margin",size)
    valid=gap.isfinite()
    stats["max_margin_abs"]=float(abs(gap[valid]-nominal[valid]).max())
    assert advance[:6].count_nonzero()==0
    applied=np.fromfile(path/"poses.f32","<f4").reshape(n,4,4)
    step=advance.numpy().reshape(n,6)*np.array(STEP)
    r=Rotation.from_rotvec(step[:,3:]).as_matrix()
    Ta=np.repeat(np.eye(4)[None],n,axis=0)
    Ta[:,:3,:3]=r
    Ta[:,:3,3]=step[:,:3]
    errors["pose_max"]=float(np.max(abs(applied-Ta@raw[2])))
    xyz=np.einsum("bij,bj->bi",r[ids//384],g[:,:3])+step[ids//384,:3]
    normals=np.einsum("bij,bj->bi",r[ids//384],g[:,3:6])
    w=action.numpy().ravel()[ids]
    alpha=np.where(ids%2==0,(1.-w)*g[:,7],.8*(w+.25))
    errors["center_max"]=float(abs(xyz-moved[:,:3]).max())
    errors["normal_max"]=float(abs(normals-moved[:,3:6]).max())
    errors["peak_max"]=float(abs(alpha-moved[:,7]).max())
    assert np.array_equal(g[:,[6,8,9,10]],moved[:,[6,8,9,10]])
    closed=unpack((path/"field.sg16").read_bytes())
    active_mask=closed[old:,10]>0.
    assert len(closed)==points and int(active_mask.sum())==record["active"]
    assert not np.any(active_mask & (moved[old:,7]==0.))
    assert int((moved[old:,7]>0.).sum())==record["born"]
    assert not np.any((ids[:old]&1)!=0)
    print(path.name,errors,stats,flush=True)
    assert errors["cholesky"]<2.e-5 and errors["unwhite"]<1.e-4 and errors["residual"]<1.e-4
    assert max(errors.values())<.001 and stats["largest_gap"]<.0001 and stats["max_margin_abs"]<.001
    return dict(probe=path.name,writes=n,points=points,tiles=size,source=record["source"],
                before=record["old"],born=record["born"],active=record["active"],**errors,**stats)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(4)
    data=[]
    for name in sys.argv[1:]:
        file=ROOT/"preflight"/("entry.json" if name=="rawdesk2" else name+".json")
        result=audit(ROOT/"preflight"/name,json.loads(file.read_text()),TRACKS["raw"]/"external/1_desk2/mav0")
        data.append(result)
    publish(OUT,"equations",data)
