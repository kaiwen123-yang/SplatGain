"""Oriented surface votes and versioned leave-one-source proposals in anchor coordinates."""
from dataclasses import dataclass
import numpy as np
from splatgain.v3i_fusion import Ledger,SourceState,back,local,world

UNKNOWN,SAME,OCCLUDER,BEHIND,EDGE=range(5)


def normals(depth,pixels,K,step=3):
    """Only trust two measured, short, non-collinear tangents through a smooth patch."""
    h,w=depth.shape
    y,x=np.divmod(pixels.clip(min=0),w)
    xx=x[:,None]+np.array([0,-step,step,0,0])
    yy=y[:,None]+np.array([0,0,0,-step,step])
    valid=(pixels>=0)&((xx>=0)&(xx<w)&(yy>=0)&(yy<h)).all(1)
    d=depth[yy.clip(0,h-1),xx.clip(0,w-1)].astype('f')*.001
    valid&=(d>0).all(1)&(abs(d-d[:,0:1]).max(1)<.04+.021*d[:,0])
    xyz=back(np.stack([xx,yy],-1).reshape(-1,2),d.reshape(-1),K).reshape(-1,5,3)
    v=np.cross(xyz[:,2]-xyz[:,1],xyz[:,4]-xyz[:,3])
    length=np.linalg.norm(v,axis=1)
    good=valid&(length>1.e-9)
    v/=np.maximum(length[:,None],1.e-9)
    v[~good]=0
    return v.astype('f'),good


def classify(base,sample,present,normal,other,R,delta_z,old_weight):
    """Signed camera-Z change distinguishes a closer blocker from free-space evidence."""
    z=base[:,2]
    tol=np.minimum(.15,.03+.007*z*z)
    n2=other@R.T
    both=(np.linalg.norm(normal,axis=1)>.5)&(np.linalg.norm(n2,axis=1)>.5)
    orient=abs((normal*n2).sum(1))
    d=sample[:,:3]-base[:,:3]
    plane=np.maximum(abs((d*normal).sum(1)),abs((d*n2).sum(1)))
    width=np.minimum(.07,.012+.003*z*z)
    compatible=(old_weight>0)&np.where(both,(orient>=.80)&(plane<=width),
                                         (abs(delta_z)<.50*tol)&(old_weight>.45))
    tag=np.where(~present,UNKNOWN,np.where(delta_z < -tol,OCCLUDER,
                np.where(delta_z>tol,BEHIND,np.where(compatible,SAME,EDGE)))).astype('u1')
    quality=np.where(both,np.exp(-.5*(plane/width)**2)*orient**2,.35)
    return tag,np.where(tag==SAME,old_weight*quality,0.).astype('f')


@dataclass
class Choices:
    surface: Ledger
    label: np.ndarray
    normal: np.ndarray
    original: np.ndarray
    alternative: np.ndarray
    source: np.ndarray
    count: np.ndarray
    total: np.ndarray


def associate(table,T,K,depth,poses):
    count=len(table.ids)
    N=len(table.weight[0])
    tags=np.zeros((count,N),'u1')
    tags[0]=SAME
    weight=np.zeros_like(table.weight)
    weight[0]=1.
    base=table.values[0]
    normal,_=normals(depth(table.ids[0]),table.pixels[0],K)
    for row,key in enumerate(table.ids[1:],1):
        pose=poses[key]
        other,_=normals(depth(key),table.pixels[row],K)
        R=T[:3,:3].T@pose[:3,:3]
        sample=table.values[row]
        delta=local(world(sample[:,:3],T),pose)[:,2]-local(world(base[:,:3],T),pose)[:,2]
        tags[row],weight[row]=classify(base,sample,table.pixels[row]>=0,normal,other,R,
                                         delta,table.weight[row])
    return propose(Ledger(table.ids,table.pixels,table.values,weight),tags,normal)


def propose(surface,tags,normal):
    """Propose removal of one active non-anchor vote per ray and prove exact reinstatement."""
    state=SourceState(surface)
    original,count,total=state.read()
    moment=surface.values-original[None]
    strain=np.linalg.norm(moment[:,:,:3],axis=2)+.04*abs(moment[:,:,3:]).mean(2)
    merit=np.where(state.active,strain*surface.weight,-1.)
    merit[0]=-1.
    sid=np.where(count>1,merit.argmax(0),-1)
    receipts=[]
    for row,key in enumerate(surface.ids):
        sites=np.flatnonzero(sid==row)
        if len(sites):
            receipts.append(state.withdraw(key,sites,generation=state.generation))
    alt,new,_=state.read()
    if not np.array_equal(count-new,(sid>=0).astype('i2')):
        raise ValueError('wrong proposal counts')
    for receipt in reversed(receipts):
        state.restore(receipt)
    if any(not np.array_equal(x,y) for x,y in zip((original,count,total),state.read(),strict=True)):
        raise ValueError('rollback changed surface')
    return Choices(surface,tags,normal,original,alt,sid.astype('i2'),count,total)


def features(c,T,old,stale,conflict):
    xyz=c.original[:,:3]
    diff=c.alternative-c.original
    anchor=c.surface.values[0]
    ids=c.surface.ids
    distant=abs(ids-ids[0])>1280
    inc=(c.normal*xyz).sum(1)/np.maximum(.01,np.linalg.norm(xyz,axis=1))
    flags=np.stack([(c.label==i).sum(0)/6 for i in range(5)],axis=-1)
    # No time, lap identity, query or post-update witness in the predictor inputs.
    return np.column_stack((xyz/4.,c.original[:,3:],c.normal,inc,c.count/7,c.total/7,
          (c.surface.weight[distant]>0).sum(0)/2,flags,conflict/6,(c.source>=0),
          (diff[:,:3]*100).clip(-4,4),(diff[:,3:]*10).clip(-2,2),
          ((xyz-old[:,:3])*20).clip(-2,2),((xyz-stale[:,:3])*20).clip(-2,2),
          ((anchor[:,:3]-xyz)*50).clip(-2,2),((anchor[:,3:]-c.original[:,3:])*5).clip(-2,2))).astype('f')
