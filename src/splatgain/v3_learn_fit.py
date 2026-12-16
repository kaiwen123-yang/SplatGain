"""Training-only controls, supervision, unrolling and matched solver interfaces."""
import torch
import torch.nn.functional as F

from .v3_learn import (camera_delta, camera_terms, composite, edit, gradients,
                       loss_at, profile, proposal, Update)


def objective(packet, route='full'):
    return [(1.,packet['cur'])] + ([] if route=='no_history' else [(.5,packet['old'])])


def adam(packet, steps, route='full'):
    """Projected Adam reference; preserve moments and halfway state for replay."""
    p = packet['p']
    views = objective(packet,route)
    x = p.new_zeros(len(p),13)
    m,v,mid = x,x,x
    with torch.enable_grad():
        for i in range(1,steps+1):
            x = x.detach().requires_grad_(True)
            grad, = torch.autograd.grad(loss_at(edit(p,x),views).sum(), x)
            m = .9*m + .1*grad
            v = .999*v + .001*grad.square()
            x = (x.detach() - .16*(m/(1-.9**i))/((v/(1-.999**i)).sqrt()+1e-7)).clamp(-1,1)
            if i==max(1,steps//2):
                mid = x
    return dict(x=x,m=m,v=v,mid=mid)


def lm(packet, damping=.015):
    """Per-point damped Gauss-Newton on 2x2 RGB, depth and opacity, fixed neighbours.

    Obtain all 13-column site Jacobians by forward differentiation. Residual
    rows for different sites are independent in this conditional raster.
    """
    p = packet['p']
    def residual(dx):
        rows = []
        for w,view in objective(packet):
            img = composite(edit(p,dx),view)[0]
            obs = view['obs']
            z = img[...,3:4]/img[...,4:].clamp_min(1e-4)
            valid = obs[...,3:4]>.12
            rgb = img[...,:3]+.05*(1-img[...,4:])-obs[...,:3]
            err = torch.cat((rgb,valid*.2*torch.asinh((z-obs[...,3:4])/.04),
                             valid*.3*(1-img[...,4:])), -1)
            rows.append((w**.5*view['inside'][...,None]*err).flatten(1))
        return torch.cat(rows,-1)
    eye = torch.eye(13,device=p.device)
    zero = p.new_zeros(len(p),13)
    def vectorized(d):
        return residual(zero+d)
    J = torch.func.jacfwd(vectorized)(eye[0]*0)
    H = J.transpose(1,2) @ J + damping*eye
    b = J.transpose(1,2) @ residual(zero)[...,None]
    dx = -torch.linalg.solve(H,b).squeeze(-1)
    return dx.clamp(-1,1)


def costs(p, changed, views):
    # Conditional expected local reconstruction error. Fixed cost keeps an
    # untouched point legal when the two predictions coincide.
    return torch.stack((loss_at(p,views),loss_at(changed,views)+.0005,
                        loss_at(p,views,'drop')+.0005,
                        loss_at(changed,views,'split')+.002),-1)


def solve(packet, kind='analytic', steps=8):
    """Sensor-only closed form, Adam-K, or LM-K control. No learned weights."""
    p = packet['p']
    views = objective(packet)
    A,r,B,w = camera_terms(p, packet['cur'])
    x,gains,_ = profile(A,r,B,w,w.new_full((6,),2.))
    if kind == 'analytic':
        d = -(.25*gradients(p,views).mul(150).tanh())
    elif kind == 'adam':
        d = adam(packet,steps)['x']
    elif kind == 'lm':
        d = lm(packet)
    else:
        raise ValueError('unknown solver')
    # Shared second solve on the discrete claims actually proposed.
    delta = camera_delta(packet,.003*(x/.003).tanh())
    first = costs(p,edit(p,d+delta),views)
    label = first.argmin(1)
    claim = torch.stack((label==2,label==3),1).to(p)
    x,_,joint = profile(A,r,B,w,w.new_full((6,),2.),claim)
    pose = .003*(x/.003).tanh()
    c = costs(p,edit(p,d+camera_delta(packet,pose)),views)
    return Update(d,-c,pose,p.new_tensor(-1.),gains,joint,None)


def fit_step(model, packet, later, teacher, tokens, route, state=None):
    """One sensor update. The model is run before reading the future supervision."""
    out = model(packet,tokens,route,state)
    p = packet['p']
    changed = proposal(packet,out)
    views = objective(packet,route)
    if route!='no_future':
        views = views + [(1.,later)]
    with torch.no_grad():
        reference = edit(p,teacher)
        # Actual frozen-context alternatives supply delayed defects, not action IDs
        # inherited from the network. Unseen rays have no supervision.
        labels = costs(p,reference,views)
        target = labels.argmin(1)
        delayed = labels[:, :1]-labels
        # Independent evidence for applying a pose correction to future inputs.
        # This is a one-step proxy; long-term trigger effects need full replays.
        v = later if route!='no_future' else packet['cur']
        pose_only = edit(p,camera_delta(packet,out.pose.detach()))
        effect = loss_at(p,[(1.,v)])-loss_at(pose_only,[(1.,v)])
        propagate = (effect.mean()>.00005).float()
    score = costs(p,changed,views)
    expected = (out.logits.softmax(-1)*(score-score[:, :1])).sum(1).mean()
    structural = F.cross_entropy(out.logits,target)
    distill = F.smooth_l1_loss(out.delta,teacher)
    delay = F.smooth_l1_loss(20*out.gains,20*delayed.clamp(-.05,.05))
    gate = F.binary_cross_entropy_with_logits(out.propagation,propagate)
    loss = structural + distill + 5*expected + .25*delay + .10*gate
    values = torch.stack((loss,structural,distill,expected,delay,gate,
                          (out.logits.argmax(1)==target).float().mean(),
                          out.pose.norm(),out.joint))
    return loss, values.detach(), out


def unroll(model, packet, later, teacher, tokens, route, steps=1):
    """Truncated refinement at a fixed real prefix. Refresh geometry, reuse state.

    Hard topology is applied on evaluation. Gradients traverse continuous
    refinements, the residual solve and recurrent camera memory during fitting.
    """
    if not 1<=steps<=4:
        raise ValueError('unroll length must be 1..4')
    state,loss,stats = None,0.,0.
    for i in range(steps):
        value,logs,out = fit_step(model,packet,later,teacher,tokens,route,state)
        state = out.memory
        loss = loss+value
        stats = stats+logs
        if i+1<steps:
            alpha = out.logits.softmax(1)[:, 1:2]
            step = (out.delta+camera_delta(packet,out.pose))*alpha
            packet = dict(packet,p=edit(packet['p'],step))
            teacher = (teacher-step.detach()).clamp(-1,1)
    return loss/steps,stats/steps,out


def corrupted(packet, ref, mode):
    """Replay a halfway optimizer state or an erroneous signed step and recovery."""
    if mode=='clean':
        return packet,ref['x']
    if mode not in ('mid','wrong'):
        raise ValueError('unknown state')
    d = ref['mid'] if mode=='mid' else -.75*ref['mid']
    return dict(packet,p=edit(packet['p'],d)),(ref['x']-d).clamp(-1,1)


def verify_action(packet, result, independent):
    """Veto a proposed non-keep without replacing it by a better-looking edit.

    The independent past frame is never used in the predictor or the profile.
    Positive net reconstruction savings are required on the fitting views;
    an available third view may veto damage. Unknown support is logged.
    """
    from dataclasses import replace
    p = packet['p']
    changed = proposal(packet,result)
    action = result.logits.argmax(1)
    requested = action!=0
    def observed(views):
        c = costs(p,changed,views)
        return c[:,0]-c.gather(1,action[:,None]).flatten()
    fitting = observed(objective(packet))>0.
    conflict = torch.zeros_like(fitting)
    supported = torch.zeros_like(fitting)
    if independent is not None:
        # Same 2x2 stencil with precisely one old camera, at least two
        # accepted map observations before the current frame.
        supported = independent['inside'].sum(1)>0
        raw = loss_at(p,[(1.,independent)])
        alternatives = [loss_at(changed,[(1.,independent)],k)
                        for k in ('edit','drop','split')]
        held = torch.stack([raw,*alternatives],1)
        conflict = supported & (held.gather(1,action[:,None]).flatten()>raw)
    accept = requested & fitting & ~conflict
    keep = torch.zeros_like(result.logits)
    keep[:,0] = 1
    safe = replace(result,logits=torch.where(accept[:,None],result.logits,keep))
    return safe,dict(requested=int(requested.sum()),local_reject=int((requested&~fitting).sum()),
                     third_reject=int((requested&fitting&conflict).sum()),
                     unknown=int((requested&fitting&~supported).sum()))
