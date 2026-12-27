"""Inject signed cross-source feature contrasts into the original six-layer mapper."""
import torch
from .v3bl_revision import Revision as ContactRevision, feedback, finish
from .v3by_mixed import route

KINDS=("joint","camera","ray","pool","diagonal","shuffled")
SWITCH=("silent","shift","reverse","no_camera","no_ray")


class Revision(ContactRevision):
    def __init__(self,features,kind="joint",width=768,heads=12):
        if kind not in KINDS or width%8:
            raise ValueError("unregistered physical route")
        super().__init__(features,"pool" if kind=="pool" else "joint",width,heads)
        self.path=kind

    def forward(self,b,features,rays,contact,*,temperature=.4,hard=False,switch="none"):
        if switch not in ("none",*SWITCH) or temperature<=0. or (hard and self.training):
            raise ValueError("invalid readout treatment")
        z=self.input(features)
        for layer in self.layers[:3]:
            z=layer(z)
        first=4.*torch.tanh(self.heads[0](z).flatten(0,1).float()/4.)
        with torch.autocast(device_type=features.device.type,enabled=False):
            result=feedback(b,contact,rays,first,temperature,self.kind,"none")
            # Old messages begin with exactly the nine normalized proposal weights.
            p=result[2][:,:9]
            cross,u,v=route(contact,rays,p,result[0],z,kind=self.path,switch=switch)
        z=z+self.message(result[2].reshape(*features.shape[:2],-1))
        z=z+cross.to(z.dtype)
        for layer in self.layers[3:]:
            z=layer(z)
        logits=first+4.*torch.tanh(self.heads[1](z).flatten(0,1).float()/4.)
        with torch.autocast(device_type=features.device.type,enabled=False):
            pose,choice,aux=finish(b,contact,result,logits,temperature,hard,self.kind,"none")
            aux.update(contrast=cross,camera_pressure=u,ray_pressure=v)
            return pose,choice,aux
