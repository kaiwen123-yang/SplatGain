"""Source-preserving writes with a block-deleted first solve."""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from .v3w_field import orient, admission, deposit, update
from .v3w_dense import packet, points, solve_packet
from .v3x_map import filtration

STRIDE = 3


def support(data,ii):
    ix,allowed = admission(ii,STRIDE)
    valid = allowed & data.valid[ii].gather(1,ix)
    return ix,valid


def annotate(data,ii,controls):
    """Spread the pre-computed analytic support at the same physical pixel addresses."""
    ix,valid = support(data,ii)
    f = controls.new_zeros((len(ii)*19200,3))
    uid = (torch.arange(len(ii),device=ii.device)[:,None]*19200+ix)[valid]
    assert len(uid)==len(controls)
    selected = torch.stack((controls[:,0].log(),controls[:,3]-1.,torch.ones_like(controls[:,0])),1)
    f[uid] = selected
    groups = F.avg_pool2d(f.view(len(ii),120,160,3).permute(0,3,1,2),5,1,2)*25.
    smoothed = torch.cat((groups[:,:2]/groups[:,2:].clamp_min(1.),groups[:,2:]/3.),1)
    return smoothed.flatten(2).transpose(1,2).contiguous()


def adjusted(g,controls):
    return torch.cat((g[:,:7],g[:,7:11]*controls,g[:,11:]),1)


def materialize(data,start,end,model=None,domain=None,intervene="none",batch=6):
    """Window [start,end). Unmaterialized predecessors may vote but never receive writes."""
    if not (0<=start<end<=len(data.T) and batch>0):
        raise ValueError("invalid write interval")
    if model is not None and (domain is None or domain.shape!=(end-start,19200,3)):
        raise ValueError("mismatched coverage")
    cells,locations,twists = [],[],[]
    ledger = None
    for k in range(start,end,batch):
        right = min(k+batch,end)
        ii = torch.arange(k,right,device=data.T.device)
        p = packet(data,ii)
        y = (solve_packet(p) if model is None else
             model(p,domain[k-start:right-start],intervene=intervene))
        out = points(p,y)
        ix,valid = support(data,ii)
        b = torch.arange(len(ix),device=ii.device)[:,None]
        scale = (out["width"][b,ix]*p["q"][b,ix,2].clamp_min(.1)*STRIDE/
                 torch.sqrt(data.K[0,0]*data.K[1,1]))
        g = torch.cat((out["center"][b,ix],orient(out["normal"][b,ix]),
                       torch.stack([scale,scale,scale*out["axial"][b,ix]],-1),
                       out["alpha"][b,ix,None],out["rgb"][b,ix]),-1)
        src = out["ids"]-19200*start
        layer = dict(prior=src.clamp_min(0),share=out["share"]*(src>=0),shift=out["change"])
        ledger = deposit(layer,ledger,(end-start)*19200)
        cells.append(g[valid])
        locations.append(((ii[:,None]-start)*19200+ix)[valid])
        twists.append(out["twist"])
    return update(torch.cat(cells),torch.cat(locations),ledger),torch.cat(twists)


@torch.no_grad()
def prepare(data,start,end):
    ii = torch.arange(start,end,device=data.T.device)
    direct,_ = materialize(data,start,end)
    _,valid = support(data,ii)
    view = SimpleNamespace(T=data.T[ii],depth=data.depth[ii],K=data.K)
    fixed = filtration(view,direct,valid.sum(1).cpu().numpy(),STRIDE)
    return adjusted(direct,fixed),fixed,annotate(data,ii,fixed)
