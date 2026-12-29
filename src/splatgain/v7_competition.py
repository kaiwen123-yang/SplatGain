"""Couple per-depth colour hypotheses and the camera/visible-atom graph in one residual system."""
import torch
from torch import nn
import torch.nn.functional as F
from .v7_cavity import solve
from .v7_system import precision,conditional
from .v7_graph import network_links
from .v7_ownership import Ownership,Local,exchange,head,WIDTH,READOUT

KINDS=("joint","pooled","outer","both","features","noexchange")


def cues(b):
    stereo=b["stereo"]
    z=stereo[...,0]
    lower=b["depth"]
    rear=b["proposal"][...,1]
    # The alternatives remain separate; matching does not create a surface by itself.
    gaps=torch.stack([b["mutual"].float(),(z-lower)*10.,(z-rear)*10.,
             (z-b["ed"])*10.,(stereo[...,2]-stereo[...,1])*10.],-1)
    return torch.cat([stereo,gaps],-1).asinh()


def system(b,r,gates,optical,include):
    W,Q,link,old,new=network_links(b,r,precision(b,r,gates),"live")
    J=b["J_rgb"]
    A=b["A_rgb"]
    B=b["B_rgb"]
    obs=b["res_rgb"]
    hist=b["old_rgb"]
    # A large image gradient is also a source of localization noise.
    wp=optical[...,0]/(1.+.055*J.square().sum(-1)+(.55*obs).square())
    op=optical[...,1]/(1.+.055*B.square()+(.55*hist).square())
    wp*=b["legal"][...,None]
    op*=b["match"][...,None]
    if not include:
        wp=wp*0.
        op=op*0.
    data=dict(b,J=torch.cat([b["J"],J],-2),A=torch.cat([b["A"],A],-1),
           B=torch.cat([b["B"],B],-1),obs=torch.cat([b["obs"],obs],-1),
           before=torch.cat([b["before"],hist],-1))
    return data,(torch.cat([W,wp],-1),torch.cat([Q,op],-1),link,old,new)


def cavity(data,w,prior,fixed):
    result=solve(data,w,prior,leave=True,fixed=fixed)
    pose,u,V=result["other"],result["old"],result["variance"]
    energy,old,offset=conditional(data,w,pose)
    variance=V[...,6,6].clamp_min(0.)
    energy=energy+.65*(old-u[...,None]).square()*data["match"][...,None]/(1.+variance[...,None])
    move=(data["L"]*pose).sum(-1)-u
    L=torch.cat([data["L"],-torch.ones_like(u[...,None])],-1)
    scale=((L[...,None,:]@V@L[...,:,None])[...,0,0]).clamp_min(0.)
    deviation=(data["resid"]-move)/torch.sqrt(1.+scale)
    photometric=data["res_rgb"]-(data["J_rgb"]*pose[...,None,:]).sum(-1)
    previous=data["old_rgb"]-data["B_rgb"]*u[...,None]
    # Brightness and depth are measured at the same hypothesized locations.
    geom=data["obs"][...,:6]-(data["J"][...,:6,:]*pose[...,None,:]).sum(-1)
    rho=(w[0][...,6:]/(w[0][...,6:]+w[0][...,:6]+.05)).clamp(0.,1.)
    error=(1.-rho)*geom.asinh()+rho*photometric.asinh()
    msg=torch.cat([pose,u[...,None],result["v"][...,None],result["x"][:,None]-pose,
        (energy-energy[...,:1]).asinh(),energy.asinh(),old,offset,move[...,None],deviation[...,None],
        error,variance.log1p()[...,None],scale.log1p()[...,None]],-1)
    assert msg.size(-1)==40
    return msg,torch.stack([photometric,previous],-1),energy


class Competition(Ownership):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(kind if kind in KINDS[:4]else "joint",width)
        self.kind=kind
        self.edge=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,64))
        self.branch=nn.Parameter(torch.randn(4,64)*.015)
        self.residual=nn.Linear(1,64,bias=False)
        self.ask=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,132))for _ in range(2))
        self.colour=nn.ModuleList(nn.Sequential(nn.Linear(4*32+16,width),nn.LayerNorm(width))for _ in range(2))
        self.confidence=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))
        nn.init.normal_(self.confidence[-1].weight,std=.002)
        nn.init.zeros_(self.confidence[-1].bias)

    def combine(self,z,e,step,corrected=None,uniform=False):
        encoded=self.edge(e)+self.branch
        original=e[...,0]
        if corrected is None:
            r=original
        else:
            r=torch.cat([corrected,original[...,2:]],-1)
        encoded=encoded+self.residual((r-original).asinh()[...,None])
        key,value=encoded.float().split(32,-1)
        ask=self.ask[step](z)
        q=ask[...,:128].float().unflatten(-1,(4,32))[:,:,None]
        temp=ask[...,128:].float().sigmoid()[:,:,None]
        attention=(F.normalize(q,dim=-1)*F.normalize(key,dim=-1)).sum(-1)*4.
        if self.pool or uniform:
            attention=attention*0.
        else:
            attention=attention-.5*torch.log1p(r.square())
        mask=e[...,15]
        weights=attention.masked_fill(mask==0.,-1.e4).softmax(-2)*mask
        gate=.5*(key.sigmoid()+q.sigmoid())
        aggregate=(weights[...,None]*gate*value).sum(-3).flatten(-2)
        confidence=weights*gate.mean(-1)*(.15+.85*temp)*mask.sum(-2,keepdim=True)
        return aggregate,confidence

    def forward(self,b,variant="live"):
        allowed=("live","fixed","mute","permute","nocross","noimage","uniform","nocolor","nomatch","nophotofit")
        if variant not in allowed:
            raise ValueError(variant)
        n=b["id"].size(1)
        raw_photo=b["evidence_rgb"]
        context=cues(b)
        if variant=="nomatch":
            raw_photo=raw_photo.clone()
            raw_photo[...,3,:]=0.
            context=context*0.
        if variant=="nocolor":
            raw_photo=raw_photo*0.
            context=context*0.
        optical=variant not in ("nophotofit","nocolor")and self.kind!="features"
        sight=self.sight(b["views"])
        image=b["image"] if variant!="noimage"else b["image"]*0.
        z=self.input(torch.cat([b["features"],image,sight.mean(-2)],-1))
        radiance,mass=self.combine(z,raw_photo,0,uniform=variant=="uniform")
        z=z+.55*self.colour[0](torch.cat([radiance,context],-1))
        z=torch.cat([z,self.motion(b["motion"])[:,None]],1)
        for layer in self.layers[:2]:
            z=layer(z)
        h=self.transport(z[:,:n]).float().unflatten(-1,(4,32))
        q,k,v=h.split((8,8,16),-1)
        cross,count=exchange(q,k,v,b["id"],b["match"],self.pool or variant=="uniform")
        reply=self.transfer(torch.cat([cross,count.log1p()[...,None]],-1))
        if self.kind=="noexchange"or variant=="nocross":
            reply=reply*0.
        z=self.layers[2](torch.cat([z[:,:n]+.5*reply,z[:,n:]],1))
        raw=self.first(z[:,:n]).float()
        prior=self.prior(z,b,0)
        weight,visual=self.inspect(z[:,:n],sight,b)
        fixed=variant=="fixed"
        with torch.autocast(device_type=z.device.type,enabled=False):
            data,terms=system(b,raw,weight,mass,optical)
            msg,current,energy=cavity(data,terms,prior,fixed)
            if self.outer or variant=="mute":
                msg=msg*0.
                current=None
            if variant=="permute":
                msg=msg.roll(31,1)
                if current is not None:
                    current=current.roll(31,1)
        update=self.feedback_layer(torch.cat([raw+msg.clamp(-18.,18.),visual],-1))
        body=z[:,:n]+.65*update
        features,posterior=self.combine(body,raw_photo,1,corrected=current,uniform=variant=="uniform")
        body=body+.45*self.colour[1](torch.cat([features,context],-1))
        z=torch.cat([body,z[:,n:]],1)
        for layer in self.layers[3:]:
            z=layer(z)
        pred=raw[...,:READOUT]+self.action(z[:,:n]).float()
        second=self.prior(z,b,1)
        confidence=self.confidence(z[:,:n]).float()
        with torch.autocast(device_type=z.device.type,enabled=False):
            data,terms=system(b,pred,weight,posterior,optical)
            result=solve(data,terms,second,fixed=fixed)
            pose=result["x"]
            uv=torch.stack([result["u"],result["v"]],-1)
            link=(b["L"]*pose[:,None]).sum(-1)-uv[...,0]+uv[...,1]
            features=torch.stack([link,b["resid"]-link,count.log1p()],-1)
            condensed=torch.cat([pose[:,None].expand_as(b["L"]),uv,features],-1).asinh()
        value=head(pred+self.end(condensed).float(),pose,uv)
        value.update(first=raw,prior=prior[0],mean=second[0],energy=energy,confidence=confidence)
        return value


class LocalCompetition(Local):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(42+58+6*41+41+6*4*16+16,256),nn.SiLU(),
             nn.Linear(256,256),nn.SiLU(),nn.Linear(256,READOUT+10))

    def forward(self,b,variant="live"):
        motion=b["motion"][:,None].expand(-1,b["id"].size(1),-1)
        features=torch.cat([b["features"],b["image"],b["views"].flatten(-2),motion,
                            b["evidence_rgb"].flatten(-3),cues(b)],-1)
        raw=self.body(features).float()
        pose=raw[...,READOUT:READOUT+6].mean(1)
        pose=torch.cat([pose[:1]*0.,pose[1:]],0)
        out=head(raw[...,:READOUT],pose,raw[...,:2]*0.)
        out.update(first=out["raw"],prior=pose,mean=pose,confidence=raw[...,READOUT+6:])
        return out
