"""Closed temporal replacement under finite, shared camera alternatives."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .v3au_rays import probes
from .v3x_compact import normals

# The stable class is always kept. Structures can be admitted or rejected.
# A revisable old point can only be removed with independent measured clearance.
OPTIONS=np.array([[1.,1.,0.],[1.,1.,1.],[1.,0.,0.],[1.,0.,1.]],dtype="d")


def ownership(raw,start=0,stride=4):
    """Native phase-shifted source order within one chronological segment."""
    m=len(raw)
    if raw.shape!=(m,120,160) or m==0 or not np.isfinite(raw).all():
        raise ValueError("invalid input depths")
    y,x=np.meshgrid(np.arange((120+stride-1)//stride),np.arange((160+stride-1)//stride),indexing="ij")
    labels=[]
    for k,z in enumerate(raw):
        v=y*stride+((k//stride+x)%stride)
        u=x*stride+((k+y)%stride)
        in_view=(u<160)&(v<120)
        d=z[v.clip(max=119),u.clip(max=159)]
        ok=in_view&(d>=.30)&(d<=8.)
        labels.append((k+start)*192+(v[ok]//10)*16+u[ok]//10)
    return np.concatenate(labels).astype("i4")


def constellation(x,poses):
    """Scale a left translation and a rotation vector, preserving rigid motion."""
    answer=[]
    for factor in poses:
        output=np.eye(4)
        output[:3,:3]=Rotation.from_rotvec(factor*Rotation.from_matrix(x[:3,:3]).as_rotvec()).as_matrix()
        output[:3,3]=factor*x[:3,3]
        answer.append(output)
    return answer


@dataclass
class Map:
    g:np.ndarray
    old:int
    tile:np.ndarray
    K:np.ndarray
    cameras:np.ndarray
    recent:int

    def check(self):
        q=len(self.cameras)
        if (self.g.ndim!=2 or self.g.shape[1]!=14 or self.tile.shape!=(len(self.g),)
                or not 0<self.old<len(self.g) or not 2<=self.recent<q or self.K.shape!=(3,3)
                or self.cameras.shape!=(q,4,4) or not np.isfinite(self.g).all()
                or not np.isfinite(self.cameras).all() or not np.isfinite(self.K).all()):
            raise ValueError("inconsistent source state")
        if (self.tile.min()<0 or self.tile.max()>=192*q or (self.tile[:self.old]>=192*(q-self.recent)).any()
                or (self.tile[self.old:]<192*(q-self.recent)).any()):
            raise ValueError("wrong temporal ownership")

    def move(self,T):
        self.check()
        if (T.shape!=self.cameras.shape or not np.isfinite(T).all() or
                not np.allclose(T[:,3],[0,0,0,1.]) or not np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-5)
                or not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5)):
            raise ValueError("bad target cameras")
        if np.array_equal(T,self.cameras):
            return self.g.copy()
        change=T@np.linalg.inv(self.cameras)
        if not np.allclose(change[0],np.eye(4),atol=1.e-5):
            raise ValueError("first source must be fixed")
        ids=self.tile//192
        result=self.g.copy()
        d=change[ids]
        result[:,:3]=np.einsum("nij,nj->ni",d[:,:3,:3],self.g[:,:3])+d[:,:3,3]
        a=Rotation.from_quat(self.g[:,[4,5,6,3]])
        b=Rotation.from_matrix(change[:,:3,:3])
        orient=(b[ids]*a).as_quat()[:,[3,0,1,2]]
        result[:,3:7]=orient
        return result

    def layout(self,g):
        kernel=np.ascontiguousarray(np.c_[g[:,:3],normals(g.astype("d")),g[:,7],g[:,9],g[:,10]],"d")
        intrinsic=np.array([self.K[0,0],self.K[1,1],self.K[0,2],self.K[1,2]],"d")
        src=self.tile[self.old:]-192*(len(self.cameras)-self.recent)
        return kernel,intrinsic,np.ascontiguousarray(src//192,"i4")


def screening(lib,source,g,T,z,threads=1):
    a,k,_=source.layout(g)
    return lib.screens(a,np.ascontiguousarray(T[-source.recent:],"d"),k,
                       np.ascontiguousarray(z,"d"),source.old,threads)


def apply(source,g,locations,eligible,choices,*,allow_old=True,allow_new=True):
    """Commit the same camera option everywhere and use only supporting sensor tiles to retire old points."""
    if (g.shape!=source.g.shape or choices.shape!=(source.recent*192,)
            or choices.dtype.kind not in "iu" or (choices<0).any() or (choices>=4).any()
            or locations.shape!=(source.old,source.recent) or eligible.shape!=(source.old,)
            or locations.min() < -1 or locations.max()>=len(choices)):
        raise ValueError("bad substitution input")
    decision=np.zeros(source.old,dtype=bool)
    used=np.flatnonzero(eligible)
    if len(used) and allow_old:
        votes=locations[used]
        active=votes>=0
        assert np.all(active.sum(1)>=2)
        valid=(choices[np.maximum(votes,0)]>=2)&active
        decision[used]=2*valid.sum(1)>active.sum(1)
    recent=source.tile[source.old:]-192*(len(source.cameras)-source.recent)
    admitted=(choices[recent]%2==1)&allow_new
    out=g.copy()
    out[:source.old,10][decision]=0.
    out[source.old:,10][~admitted]=0.
    return out,dict(eligible=len(used),retired=int(decision.sum()),admitted=int(admitted.sum()))


def signals(lib,source,g,T,depth,eligible,*,training_target=False,threads=1):
    """Band and free-space statistics per real sensor location, never per held evaluation camera."""
    kernel,K,frame=source.layout(g)
    cameras=np.ascontiguousarray(T[-source.recent:],"d")
    depth=np.ascontiguousarray(depth,"d")
    probes_at,importance=probes(depth)
    if not len(importance):
        raise ValueError("no observed test depths")
    table=lib.trace(kernel,cameras,K,depth,frame,np.ascontiguousarray(eligible,"u1"),probes_at,
                    source.old,not training_target,threads)
    count=source.recent*192
    image,position=np.where(probes_at>=0)
    site=image*192+position//160//10*16+position%160//10
    w=importance.astype("d")
    norm=np.bincount(site,weights=w,minlength=count)
    scale=np.maximum(norm,1.)
    def aggregate(value):
        flat=value.reshape(len(site),-1)
        return np.stack([np.bincount(site,weights=t*w,minlength=count)/scale for t in flat.T],1)
    # For a locally uniform action, a measured ray sees all overlapping
    # contributions of the corresponding group. The real per-splat vote is separate.
    tau=np.einsum("vk,nkj->nvj",OPTIONS,table)
    cumulative=np.exp(-tau.cumsum(-1))
    early,through,empty=np.moveaxis(cumulative,-1,0)
    prob=early-through
    score=aggregate(np.log(.03+.97*prob))
    target=aggregate(prob)
    if training_target:
        return target,norm
    raw=np.stack([1.-early,prob,through-empty,empty],2)
    moment=aggregate(raw)
    second=np.maximum(aggregate(raw**2)-moment**2,0.)
    ref=depth.reshape(source.recent,-1)[image,position]
    features=np.column_stack((aggregate(np.log1p(table)),moment,second,score,aggregate(ref)/4.,
                              aggregate(ref*ref)/16.,aggregate(w)/4.,np.log1p(norm)))
    assert features.shape==(count,49)
    assert np.isfinite(features).all() and np.allclose(moment.reshape(count,4,4)[norm>0].sum(2),1.)
    return features,score,norm


def describe(lib,source,poses,depth,*,teacher=None,clean=None,threads=1,retain=False):
    """Five alternatives must be produced before the teacher is examined by the caller."""
    source.check()
    if (teacher is None)!=(clean is None):
        raise ValueError("teacher and unperturbed sensor locations must be supplied together")
    if len(poses)!=5 or depth.shape!=(source.recent,120,160):
        raise ValueError("wrong proposal count")
    scores,features,targets,meta,latent=[],[],[],[],[]
    norms=None
    for T in poses:
        g=source.move(T)
        loc,active,witness=screening(lib,source,g,T,depth,threads=threads)
        obs,score,total=signals(lib,source,g,T,depth,active,threads=threads)
        if norms is not None:
            assert np.array_equal(total,norms)
        norms=total
        delta=np.linalg.inv(source.cameras[-source.recent:])@T[-source.recent:]
        pose=np.c_[delta[:,:3,3]/.10,Rotation.from_matrix(delta[:,:3,:3]).as_rotvec()/.08]
        features.append(np.column_stack((obs,np.arcsinh(pose).repeat(192,axis=0))))
        scores.append(score)
        meta.append(dict(eligible=int(active.sum()),clear=int(witness[:,0].sum()),support=int(witness[:,1].sum()),
                         shift_mm=1000.*float(np.linalg.norm(delta[:,:3,3],axis=1).mean())))
        if teacher is not None:
            target,labelled=signals(lib,source,g,clean,teacher,active,training_target=True,threads=threads)
            targets.append(target)
        if retain:
            latent.append((g,loc,active))
    bundle=dict(features=np.stack(features).astype("f"),score=np.stack(scores).astype("f"),
                mass=(norms/norms.sum()).astype("f"))
    if teacher is not None:
        bundle.update(target=np.stack(targets).astype("f"),coverage=(labelled/labelled.sum()).astype("f"))
    return bundle,meta,latent
