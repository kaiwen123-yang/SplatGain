"""Delayed, cost-sensitive arbitration of edits to genuine RGB-D Gaussians.

All policy arguments must be available before the map is published. Later
views are passed only to the separate training loss. Utility units are mm
of a conditional depth, visibility and appearance surrogate, not test L1.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import Operator, Update, camera_delta, composite, edit


@dataclass
class Decision(Update):
    defer: torch.Tensor
    pending: torch.Tensor
    regret: torch.Tensor
    camera_gain: torch.Tensor
    raw_choice: torch.Tensor
    prediction: torch.Tensor
    raw_pose: torch.Tensor
    observed: torch.Tensor
    agreement: torch.Tensor


def cost(img, view):
    """Masked robust conditional cost per identity. Zero if outside all rays."""
    obs = view['obs']
    alpha = img[...,4].clamp(0.,1.)
    z = img[...,3]/alpha.clamp_min(1e-4)
    gap = z-obs[...,3]
    rgb = img[...,:3]+.05*(1-alpha[...,None])
    photo = .04*(rgb-obs[...,:3]).abs().mean(-1)
    depth = alpha*(gap.abs().clamp_max(.25) + .25*(-gap-.1).clamp(0.,.15))
    value = depth + .1*(1-alpha) + photo
    mask = view['inside'] * (obs[...,3]>.12)
    return (value*mask).sum(-1)*1000./mask.sum(-1).clamp_min(1.)


def support(v):
    return (v['inside'].bool()&(v['obs'][...,3]>.12)).any(-1)


def witness(p,q,r,v):
    """No-op minus proposal, without and with the same camera correction."""
    score = lambda points,mode='edit':cost(composite(points,v,mode)[0],v)
    base = score(p)
    return base[:,None]-torch.stack((score(q),score(p,'drop'),score(q,'split'),
                                      score(r),score(r,'split')),1)


def hypotheses(x,delta,pose):
    p = x['p']
    return p,edit(p,delta),edit(p,delta+camera_delta(x,pose))


def signed(values):
    return torch.asinh(values*.5)


def options(scores,action):
    return torch.stack((scores[:,3],scores[:,1],scores[:,4]),1) if action else scores[:,:3]


def choose(prediction, observed, seen, meta, raw_pose, policy='full'):
    """Compare current edits with waiting; keep wins unsupported ties.

    The estimated frame gain is conditional on applying a continuous edit.
    A pending action has not changed a Gaussian yet. Split and pruning of
    established points need stronger support than a small parameter update.
    """
    forecast,delayed,loss = prediction.split(5,-1)
    penalties = torch.stack([forecast.new_full((),v) for v in (.10,.80,.50)])
    valid = seen[:,0]
    mean = lambda v:(v*valid).sum()/valid.sum().clamp_min(1)
    camera_gain = mean(forecast[:,3]-forecast[:,0])
    if policy=='no_pose':
        take_pose = torch.zeros_like(camera_gain,dtype=torch.bool)
    elif policy=='force_pose':
        take_pose = torch.ones_like(camera_gain,dtype=torch.bool)
    else:
        take_pose = camera_gain>0
    def arm(a):
        return torch.where(take_pose,options(a,True),options(a,False))
    point_score = arm(forecast)-penalties-.25*arm(loss)
    delayed_score = arm(delayed)-.1
    if policy=='no_wait':
        delayed_score = delayed_score*0.-1e4
    if policy=='no_split':
        point_score = torch.cat((point_score[:,:2],point_score[:,2:]*0.-1e4),1)
        delayed_score = torch.cat((delayed_score[:,:2],delayed_score[:,2:]*0.-1e4),1)
    # Protect established layers from single-view deletion. Both sensor
    # observations have to support deleting a previously seen surface.
    old = meta[:,0]==0
    removable = ~old | (seen[:,1] & (observed[:,0,1]>.8) & (observed[:,1,1]>.8))
    permitted = torch.stack((valid,valid & removable,valid),1)
    live = point_score.masked_fill(~permitted,-1e4)
    # Delaying a drop is safe: the next independent observation must validate it.
    next_gain,next_action = delayed_score.max(1)
    defer = valid & (next_gain>live.amax(1).clamp_min(0))
    action = F.pad(live,(1,0)).argmax(1)
    pending = torch.where(defer,next_action+1,action)
    logits = F.pad(live.masked_fill(defer[:,None],-1e4),(1,0))
    regret = arm(loss).gather(1,(pending-1).clamp_min(0)[:,None]).squeeze(1)
    pose = torch.where(take_pose,raw_pose,torch.zeros_like(raw_pose))
    return logits,defer,pending,regret,camera_gain,pose,action


class DelayedOperator(nn.Module):
    """Six-layer first-stage backbone plus a shared, calibrated gain head."""
    def __init__(self,config):
        super().__init__()
        self.encoder = Operator(**config)
        self.config = self.encoder.config
        self.kind = self.encoder.kind
        self.calibrate = nn.Sequential(nn.Linear(40,128),nn.SiLU(),
                                       nn.Linear(128,96),nn.SiLU(),nn.Linear(96,15))
        # Start from a physically meaningful, conservative immediate prior.
        nn.init.zeros_(self.calibrate[-1].weight)
        nn.init.zeros_(self.calibrate[-1].bias)
        self.trained_recurrence = False

    def forward(self,x,tokens,route='full',state=None,*,policy='full'):
        if set(x)!={'p','ids','meta','cur','old'}:
            raise ValueError('only sensor packet fields may enter the policy')
        if state is not None:
            raise ValueError('this model was trained without recurrent carry')
        if route not in ('full','wrong_visibility','no_history'):
            raise ValueError('unknown training route')
        if policy not in ('full','no_wait','no_split','no_pose','force_pose','immediate'):
            raise ValueError('unknown policy')
        base = self.encoder(x,tokens,route)
        p,q,r = hypotheses(x,base.delta,base.pose)
        with torch.no_grad():
            current = witness(p,q,r,x['cur'])
            prior = witness(p,q,r,x['old']) if route!='no_history' else torch.zeros_like(current)
            ok = support(x['cur'])
            old_ok = support(x['old']) & (route!='no_history')
            seen = torch.stack((ok,old_ok),1)
            observed = torch.stack((current,prior),1)
            avg = (current+.5*prior)/(ok.float()+.5*old_ok).clamp_min(.5)[:,None]
        data = torch.cat((signed(current),signed(prior),x['meta'],seen.float(),base.delta,
                          base.logits.clamp(-8,8),base.gains*10,
                          x['p'][:,15:16],x['p'][:,12:15]),1)
        calibrated = self.calibrate(data).float()
        shift,wait,risk = calibrated.chunk(3,-1)
        forecast = (.35*avg + 4*shift).clamp(-50.,50.)
        delayed = (2*wait).clamp(-40.,40.)
        harm = F.softplus(2*risk-1).clamp_max(50.)
        pred = torch.cat((forecast,delayed,harm),1)
        arbitration = (torch.cat((avg,avg*0.,avg*0.),1) if policy=='immediate' else pred)
        logits,defer,pending,regret,gain,pose,action = choose(
            arbitration,observed,seen,x['meta'],base.pose,policy)
        # A camera proposal changes only selected write coordinates. The
        # independent front end retains responsibility for anchor revisions.
        return Decision(base.delta,logits,pose,-base.pose.new_ones(()),forecast,
                        base.joint,None,defer,pending,regret,gain,action,pred,
                        base.pose,observed,seen)


def load(path,device='cuda'):
    from .v3_learn_data import guard
    data = torch.load(Path(path),map_location='cpu',weights_only=True)
    if data.get('format')!='delayed-v1' or data.get('complete') is not True:
        raise ValueError('not a completed delayed-update model')
    for scene in data['scenes']:
        guard(scene,True)
    net = DelayedOperator(data['network'])
    net.load_state_dict(data['model'],strict=True)
    net.label,net.seed = data['arm'],data['seed']
    return net.to(device).eval(),data['route'],data['tokens']



class DelayBuffer:
    """One independent review per permanent identity, never across an anchor revision.

    Record after the caller assigned fresh IDs to all split children. Review
    immediately before integrating the next accepted sensor keyframe. All
    returned gathers index the input SeedMap. New duplicate parents must be
    assigned fresh permanent IDs by the caller.
    """
    def __init__(self, *, max_splits=16, undo=True):
        self.max_splits = max_splits
        self.undo = undo
        self.items = None

    @staticmethod
    def identifiers(ids):
        import numpy as np
        array = np.asarray(ids,dtype=np.int64)
        if array.ndim!=1 or (array<0).any() or len(np.unique(array))!=len(array):
            raise ValueError('need unique permanent nonnegative IDs')
        return array

    def record(self,ids_before,ids_after,x,out,gather,epoch):
        import numpy as np
        from .v3_learn import proposal,split
        if self.items is not None:
            raise ValueError('review or expire the previous decision first')
        old,new = map(self.identifiers,(ids_before,ids_after))
        parent = torch.as_tensor(gather).cpu().numpy()
        if parent.shape!=new.shape or np.any((parent<0)|(parent>=len(old))):
            raise ValueError('bad parent gather')
        selected = x['ids'].cpu().numpy()
        action = out.logits.argmax(1).detach().cpu()
        delayed = out.defer.cpu()
        regret = out.regret.detach().cpu()
        # A published deletion cannot be reversed by guessing a lost ID.
        # Only retained splats or a not-yet-published decision can be reviewed.
        check = delayed | ((action==1)|(action==3)) & (regret>.10) & self.undo
        take = check.nonzero().flatten()
        if not len(take):
            return 0
        rows = selected[take.numpy()]
        remap = np.full(len(old),-1,np.int64)
        # Last occurrence is the new child for a split.
        np.maximum.at(remap,parent,np.arange(len(parent)))
        if np.any(remap[rows]<0):
            raise ValueError('review references a deleted point')
        permanent = old[rows]
        child = new[remap[rows]]
        has_child = child!=permanent
        if not np.isin(permanent,new).all():
            raise ValueError('original ID must survive a split')
        if np.any(has_child&(action[take].numpy()!=3)):
            raise ValueError('unexpected duplicated parent')
        captured = x['p'].detach().cpu()[take].clone()
        proposed = proposal(x,out).detach().cpu()[take].clone()
        actual = torch.where(delayed[take],out.pending.cpu()[take],
                             torch.where(torch.from_numpy(has_child),3,1))
        a,b = split(proposed)
        expected = torch.where(delayed[take,None],captured,
                               torch.where(torch.from_numpy(has_child)[:,None],a,proposed))
        self.items = dict(uid=permanent.copy(),child=np.where(has_child,child,-1),
                          epoch=epoch,original=captured,proposal=proposed,expected=expected,
                          expected_child=b,action=actual,deferred=delayed[take])
        return len(take)

    def expire(self):
        n = len(self.items['uid']) if self.items else 0
        self.items = None
        return n

    @torch.no_grad()
    def review(self,model,ids,frame,epoch,*,witnesses=None):
        import numpy as np
        from .v3_learn_data import packed,visibility,write_ready
        ids = self.identifiers(ids)
        identity = torch.arange(len(ids))
        if len(ids)!=len(model.counts) or frame.time<=model.last_time:
            raise ValueError('need a later sensor view and matching identity table')
        info = dict(pending=0,stale=0,checked=0,unseen=0,accepted=0,withdrawn=0,
                    undone_splits=0,accepted_splits=0,accepted_drops=0,over_budget=0)
        record = self.items
        if not record:
            return model,identity,info
        info['pending'] = self.expire()
        if epoch!=record['epoch']:
            info['stale'] = info['pending']
            return model,identity,info
        p = packed(model.field)
        order = np.argsort(ids)
        def lookup(u):
            if not len(ids):
                return np.full(len(u),-1,np.int64)
            row = order[np.searchsorted(ids[order],u).clip(max=len(ids)-1)]
            return np.where(ids[row]==u,row,-1)
        primary = lookup(record['uid'])
        secondary = lookup(record['child'])
        if not len(ids):
            info['stale'] = info['pending']
            return model,identity,info
        ok = torch.from_numpy(primary>=0) & (p[primary]==record['expected']).all(1)
        ok &= (torch.from_numpy(record['child']<0) |
               (torch.from_numpy(secondary>=0) & (p[secondary]==record['expected_child']).all(1)))
        info['stale'] = int((~ok).sum())
        if not ok.any():
            return model,identity,info
        row = primary[ok.numpy()]
        child = secondary[ok.numpy()]
        original,proposed = record['original'][ok],record['proposal'][ok]
        action,waiting = record['action'][ok],record['deferred'][ok]
        # Remove the reviewed children before comparing parent-only and
        # parent-plus-child hypotheses in the common, fresh sensor view.
        neutral = p.clone()
        neutral[row] = original
        retain = np.ones(len(p),bool)
        retain[child[child>=0]] = False
        where = np.cumsum(retain)[row]-1
        view = visibility(neutral[retain],where,frame)
        img,vis = composite(original,view)
        c0 = cost(img,view)
        outcomes = torch.stack([cost(composite(proposed,view,k)[0],view)
                                for k in ('edit','drop','split')],1)
        measured = support(view)&(vis.amax(1)>.01)
        gain = c0-outcomes.gather(1,(action-1)[:,None]).squeeze(1)
        fee = torch.tensor([.1,.8,.5])[action-1]
        accept = waiting & measured & (gain>fee)
        undo = ~waiting & measured & (gain<-.10)
        if witnesses is not None:
            from .v3b_map_guard import confirm_pending
            take=accept.nonzero().flatten()
            passed=confirm_pending(original[take],proposed[take],action[take],
                                   witnesses,model.last_time)
            info.update(witness_tested=len(take),witness_blocked=int((~passed).sum()))
            accept[take]=passed
        split_ids = (accept&(action==3)).nonzero().flatten()
        if len(split_ids)>self.max_splits:
            rank = torch.argsort(gain[split_ids],descending=True,stable=True)
            accept[split_ids[rank[self.max_splits:]]] = False
            info['over_budget'] = len(split_ids)-self.max_splits
        info.update(checked=int(measured.sum()),unseen=int((~measured).sum()),
                    accepted=int(accept.sum()),withdrawn=int(undo.sum()),
                    undone_splits=int((undo&(action==3)).sum()),
                    accepted_splits=int((accept&(action==3)).sum()),
                    accepted_drops=int((accept&(action==2)).sum()))
        change = accept | undo
        if not change.any():
            return model,identity,info
        drop_child = torch.from_numpy(child[(child>=0)&undo.numpy()])
        all_rows = torch.cat((torch.from_numpy(row)[change],drop_child))
        updated = torch.cat((torch.where(undo[:,None],original,proposed)[change],p[drop_child]))
        choice = torch.cat((torch.where(undo,1,action)[change],torch.full_like(drop_child,2)))
        selected = dict(ids=all_rows,p=p[all_rows],meta=torch.zeros(len(choice),3))
        logits = F.one_hot(choice,4).float()
        result,gather,_ = write_ready(model,selected,updated,logits,max_splits=self.max_splits)
        return result,gather,info
