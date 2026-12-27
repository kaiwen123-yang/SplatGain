"""A matched six-block Transformer with camera refits checked by opposite target rows."""
import torch
from .v3ah_choices import Revision,options,energies
from .v3bd_predict import local,fraction,commit,normalize

KINDS=("joint","plain","pool","external","sequential","half")
EXTRA=("mute","shift","stop","complete","last","self","stationary","first_only","zero_action")


def scores(board,transfer,u,values,mode):
    if mode in ("joint","sequential"):
        result=energies(board,u,values,mode)
        return normalize(board,result-result[:,:1])
    if mode=="half":
        off=local(transfer,u,values,"zero")[0]
        on=local(transfer,u,values,"all")[0]
        # At a=1/2, use the actual quadratic (not the secant line).
        from .v3bd_predict import coefficient
        rgrad=coefficient(transfer,u)[3]
        delta=values[None]-u[:,None]
        rchange=((rgrad[:,None]+delta@transfer.second)*delta).sum(-1)
        result=.5*(off+on)-.125*(rchange-rchange[:,:1])
    else:
        result=local(transfer,u,values,mode)[0]
    return normalize(board,result)


class Predict(Revision):
    def __init__(self,features,kind,width=768,heads=12):
        if kind not in KINDS:
            raise ValueError("unregistered camera rule")
        super().__init__(features,"pool" if kind=="pool" else "joint",width=width,heads=heads)
        self.variant=kind

    def forward(self,board,b,features,*,temperature=.4,hard=False,intervention="none"):
        if intervention not in ("none",*EXTRA) or temperature<=0.:
            raise ValueError("unknown transfer experiment")
        mode={"plain":"sequential","sequential":"sequential","half":"half"}.get(self.variant,"adaptive")
        last={"sequential":"sequential","half":"half"}.get(self.variant,"adaptive")
        if intervention=="self":
            mode=last="joint"
        elif intervention=="last":
            last="sequential"
        elif intervention=="first_only":
            last="joint"
        elif intervention=="zero_action":
            last="zero"
        choices,valid=options(board)
        z=self.input(features)
        for layer in self.layers[:3]:
            z=layer(z)
        first=4.*torch.tanh(self.heads[0](z).flatten(0,1).float()/4.)
        with torch.autocast(z.device.type,enabled=False):
            empty=torch.zeros_like(board.direct)
            e0=scores(board,b,empty,choices,mode)
            logits=(first-e0).masked_fill(~valid,-torch.inf)
            prob=(logits/temperature).softmax(-1)
            a=prob@choices
            e1=scores(board,b,a,choices,mode)
            change=e1-e0
            contact=torch.cat([prob,a,e0.asinh(),(32.*change).asinh()],1)
            if intervention=="mute" or self.variant=="external":
                contact=torch.zeros_like(contact)
            if intervention=="shift":
                contact=contact.view(*z.shape[:2],-1).roll(1,1).flatten(0,1)
        z=z+self.message(contact.reshape(*z.shape[:2],-1))
        for layer in self.layers[3:]:
            z=layer(z)
        final=first+4.*torch.tanh(self.heads[1](z).flatten(0,1).float()/4.)
        with torch.autocast(z.device.type,enabled=False):
            cost=e1 if last==mode else scores(board,b,a,choices,last)
            prefs=(final-cost).masked_fill(~valid,-torch.inf)
            density=(prefs/temperature).softmax(-1)
            u=choices[prefs.argmax(-1)] if hard else density@choices
            if last=="adaptive":
                t=fraction(b,u)
            else:
                t=first.new_tensor({"half":.5,"joint":1.,"sequential":0.,"zero":0.}[last])
            if intervention in ("stop","complete"):
                t=t.new_tensor(float(intervention=="complete"))
            x=commit(board,u,t)
            if intervention=="stationary":
                x=torch.zeros_like(x)
            return x,u,dict(prob=density,first=a,response=change,scores=prefs,fraction=t)
