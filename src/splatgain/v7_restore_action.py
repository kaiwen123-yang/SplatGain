"""Fixed proposal set for measuring whether responsibility improves the realised intervention."""
import math
import torch
from scipy.spatial.transform import Rotation
from .v7_write import unpack_record,move,shift_cameras
from .v7_remedy import displacement


def candidates(b,r):
    px=r["px"].long()
    z=b["measured"]
    weights=(b["available"]&((b["obs"].abs()<1.5))).sum(-1)
    agree=((b["depth"]-z).abs()<=.03)&(weights>=2)
    eligible=(z>=.30)&(z<=8.)&agree&b["legal"]
    dz=b["ed"]-z
    # All rankers see an identical geometric eligibility mask.
    scores=(.25+(.75*(1.-b["opacity"])))+dz.clamp(-.02,.15)*4.
    a=unpack_record(r)
    proposed=a["prob"][...,3]*a["birth"]*torch.sigmoid(2.*a["value"][...,2])
    hidden=r.get("restore",a["prob"]).float()[...,3]
    effect=r.get("effect",a["value"]).float()[...,2]
    physical=hidden*torch.sigmoid(effect*3.)
    return eligible,dict(analytic=scores,policy=proposed,permuted=proposed.roll(127,1),
               assigned=physical,hybrid=physical*.5+proposed*.5)


def rank(eligible,scores,maximum=128):
    common=eligible.sum(1).clamp_max(maximum)
    idx=scores.masked_fill(~eligible,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:maximum]
    flag=torch.arange(idx.size(1),device=idx.device)[None]<common[:,None]
    cam=torch.arange(len(idx),device=idx.device)[:,None].expand_as(idx)
    return cam[flag],idx[flag]


def create(b,r,rgb,poses,k,indices):
    frame,index=indices
    px=r["px"].long()[frame,index]
    z=b["measured"][frame,index]
    h,w=rgb.shape[1:3]
    y,x=px//w,px%w
    direction=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(z)],-1)
    t=z.new_tensor(poses)
    loc=t[frame,:3,3]+(t[frame,:3,:3]@direction[...,None]).squeeze(-1)*z[:,None]
    scale=z[:,None]/math.sqrt(k[0]*k[1])*z.new_tensor([.66,.66,.29])
    quat=z.new_tensor(Rotation.from_matrix(poses[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    color=rgb[frame,y,x].float()/255.
    return torch.cat([loc,quat[frame],scale,torch.full_like(z,.71)[:,None],color],1)


def pose_and_move(f,r,T,force_legacy=False):
    y=unpack_record(r)
    y["match"]=r["match"]
    corrected=shift_cameras(T,y["x"])
    if not force_legacy and "restore"in r:
        revised=f.clone()
        revised[:,:3]+=displacement(f,r)
    else:
        revised=move(f,r["old"].long(),y,T)
    return corrected,revised


def distance(observed,reference):
    z,a=observed[...,3],observed[...,4]
    origin,alpha=reference[...,3],reference[...,4]
    hit=a>=.5
    valid=alpha>=.5
    geo=(z-origin).abs().div(.05).clamp_max(2.)*(hit&valid)
    colour=(observed[...,:3]-reference[...,:3]).abs().mean(-1)
    return geo+1.5*(hit!=valid)+.4*(a-alpha).abs()+1.25*colour
