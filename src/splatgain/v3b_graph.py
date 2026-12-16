"""Fixed-shape, single-editor CUDA graph of the trained online decision only."""
from copy import copy
import numpy as np
import torch

from .real.sequence import Frame
from .v3_learn_data import packet, move
from .v3b_atlas import Atlas


def refresh(dst, src):
    if isinstance(dst,dict):
        if not isinstance(src,dict) or set(src)!=set(dst):
            raise ValueError('policy input keys changed')
        for name, value in dst.items():
            refresh(value,src[name])
    else:
        if (dst.shape,dst.dtype,dst.device)!=(src.shape,src.dtype,src.device):
            raise ValueError('static input mismatch')
        dst.copy_(src)


def dummy(n):
    # Independent of the stream. Graph compilation is part of initialisation.
    size=max(32,int(np.ceil(np.sqrt(n)))+2)
    K=np.array([[50.,0.,8.],[0.,50.,8.],[0.,0.,1.]])
    def frame(i):
        return Frame(str(i),float(i),K,np.eye(4),np.zeros((size,size,3),'f'),np.ones((size,size),'f'))
    first,_=Atlas.empty().integrate(0,frame(0))
    current,_=first.integrate(1,frame(1))
    return packet(first.model,current.model,frame(1),frame(0),sites=n)


class Captured:
    """One outstanding editor. Return independent outputs, never mutate a journal."""
    @torch.no_grad()
    def __init__(self, model, route, tokens):
        if model.training or not next(model.parameters()).is_cuda:
            raise ValueError('capture requires a CUDA model in evaluation mode')
        self.model,self.route,self.tokens=model,route,tokens
        self.static=move(dummy((tokens-1)//5),next(model.parameters()).device)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model(self.static,tokens,route)
        stream.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.outputs=model(self.static,tokens,route)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.no_grad()
    def __call__(self, x, tokens, route):
        if (self.tokens,self.route)!=(tokens,route):
            raise ValueError('wrong captured policy')
        refresh(self.static,x)
        self.graph.replay()
        prediction=copy(self.outputs)
        for k,v in vars(prediction).items():
            if v is not None:
                setattr(prediction,k,v.clone())
        return prediction
