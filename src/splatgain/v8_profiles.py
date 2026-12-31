"""Make foreground and disocclusion proposals from RGB-D writes alone."""
import torch
import torch.nn.functional as F


DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def border(z):
    """Votes at the four native directions. Zero or missing measurements never vote."""
    usable = (z >= 300) & (z <= 8000)
    label = torch.full_like(z, -1)
    jump = torch.zeros_like(z)
    rear = torch.zeros_like(usable)
    for r in (3, 7):
        for k, (dy, dx) in enumerate(DIRECTIONS):
            q = dy*r, dx*r
            a = torch.roll(z, q, (-2,-1))
            b = torch.roll(z, tuple(-v for v in q), (-2,-1))
            plus, minus = (a-z > 100) & (a <= 8000), (b-z > 100) & (b <= 8000)
            vote = plus.int() + minus.int()
            # Prioritize centres that have background on both sides and at shorter offsets.
            score = torch.where(vote == 2, 5 if r == 3 else 4, vote)
            accept = (score > jump) & usable
            label[accept] = k
            jump = torch.where(accept, score, jump)
            rear |= usable & (((z-a > 100) & (a >= 300)) | ((z-b > 100) & (b >= 300)))
    jump[..., :7, :] = jump[..., -7:, :] = 0
    jump[..., :, :7] = jump[..., :, -7:] = 0
    rear[..., :7, :] = rear[..., -7:, :] = False
    rear[..., :, :7] = rear[..., :, -7:] = False
    return label, jump, rear


def candidates(t, k, z, rgb, limit):
    """Keep border candidates and a separate pool of physically measured rear points."""
    fx, fy, cx, cy = k
    generator = torch.Generator(device=z.device).manual_seed(744)
    fg, bg = [], []
    for j in range(0, len(t), 12):
        d = z[j:j+12]
        direction, score, behind = border(d)
        for target, mask in ((fg,score > 0), (bg,behind)):
            i, y, x = torch.where(mask)
            if not len(x):
                continue
            rank = torch.rand(len(x), device=z.device, generator=generator)
            if target is fg:
                rank = rank + score[i,y,x].float()
            target.append(torch.stack([i+j, y, x, direction[i,y,x], rank], 1))
    def expand(groups):
        if not groups:
            raise RuntimeError("no usable depth boundaries")
        p = torch.cat(groups)
        ids = p[:, 4].topk(min(limit, len(p))).indices
        a = p[ids]
        i, y, x, angle = a[:, :4].long().T
        d = z[i,y,x].float()*.001
        ray = torch.stack([(x-cx)/fx, (y-cy)/fy, torch.ones_like(d)], 1)
        xyz = (t[i,:3,:3] @ ray[...,None]).squeeze(2)*d[:,None] + t[i,:3,3]
        color = rgb[i,y,x].float()/255.
        return dict(index=i, x=x, y=y, angle=angle, depth=d, xyz=xyz, color=color, priority=a[:,4])
    return expand(fg), expand(bg)


def witnesses(t, k, z, p):
    """Exclude the proposing view. A closer surface can hide a point, never carve it."""
    fx, fy, cx, cy = k
    h, w = z.shape[-2:]
    dirs = t[:,:3,2]
    cost = torch.cdist(t[:,:3,3], t[:,:3,3]) + 1.3*(1.-dirs@dirs.T)
    cost.fill_diagonal_(torch.inf)
    near = cost.topk(min(8, len(t)-1), largest=False).indices
    record = []
    for xyz, i in zip(p["xyz"].split(65536),p["index"].split(65536),strict=True):
        j = near[i]
        pose = t[j]
        local = ((xyz[:,None,None,:] - pose[:,:,:3,3][:,:,None,:]) @ pose[:,:,:3,:3]).squeeze(2)
        a,b,depth = local.unbind(-1)
        u = (fx*a/depth.clamp_min(.1)+cx).round().long()
        v = (fy*b/depth.clamp_min(.1)+cy).round().long()
        d = z[j,v.clamp(0,h-1),u.clamp(0,w-1)].float()*.001
        valid = (depth>.25) & (u>=0) & (v>=0) & (u<w) & (v<h) & (d>=.3) & (d<=8.)
        tol = (.016+.005*depth.square()).clamp_max(.09)
        support = valid & ((d-depth).abs()<=tol)
        free = valid & (d-depth>tol)
        record.append(torch.stack([support.sum(1),free.sum(1),valid.sum(1)],1))
    return torch.cat(record).float()


def priority(p, stats, n, rear, *, check):
    pos, neg, _ = stats.T
    score = (pos+.5)/(1.+pos+2.*neg)
    bonus = p["priority"]
    if not rear:
        bonus = bonus + (bonus >= 4).float()*.5
    if check:
        bonus = .48*bonus + 3.*score + .55*(pos>=2) - .6*(neg>pos)
    # Avoid spending the whole map on overlapping points. This is a world-space cell,
    # not an index into a sensor image.
    cell = (.009 if rear else .002)
    code = torch.floor(p["xyz"]/cell).long()
    assert code.abs().amax() < 2**19
    key = (code[:,0]<<40)+(code[:,1]<<20)+code[:,2]
    order = bonus.argsort(descending=True,stable=True)
    _, inverse = key[order].unique(return_inverse=True)
    j = torch.arange(len(order),device=order.device)
    first = torch.full_like(j,len(order)).scatter_reduce_(0,inverse,j,"amin")
    different = first[inverse]==j
    return torch.cat([order[different],order[~different]])[:n]


def surfaces(t,k,p,stats,n,rear,kind):
    """Tangent direction follows the thin contour. Width limit is measured in source pixels."""
    from scipy.spatial.transform import Rotation
    check = kind != "unchecked"
    ids = priority(p,stats,n,rear,check=check)
    num = len(ids)
    g = t.new_zeros((n,14))
    g[:,3] = 1.
    g[:,7:10] = .001
    g[:num,:3] = p["xyz"][ids]
    if num < n:
        g[num:,:3] = g[:1,:3]
    q = Rotation.from_matrix(t[:,:3,:3].cpu().numpy()).as_quat()[:,[3,0,1,2]]
    w,x,y,z = t.new_tensor(q)[p["index"][ids]].T
    angle = p["angle"][ids]
    half = t.new_tensor([0.,.25,.125,.375])[angle.clamp(0,3)]*torch.pi
    c,s = torch.cos(half),torch.sin(half)
    g[:num,3:7] = torch.stack([w*c-z*s,x*c+y*s,y*c-x*s,z*c+w*s],1)
    projected = p["depth"][ids] / (.5*(k[0]+k[1]))
    pos,neg,_ = stats[ids].T
    quality = (pos+1.)/(pos+1.+neg)
    if rear:
        r = (projected*3.4).clamp(.002,.055)
        g[:num,7:9] = r[:,None]
        g[:num,9] = r*.18
        g[:num,10] = .82 if not check else .52+.39*quality
    else:
        a,b = {"round":(1.85,1.85), "tiny":(.55,1.1),
               "contour":(.85,2.15), "unchecked":(.85,2.15)}[kind]
        g[:num,7] = projected*a
        g[:num,8] = projected*b
        g[:num,9] = projected*.32
        conf = .5+.43*quality
        if check:
            conf = conf*torch.where((neg>pos)&(pos==0),.12,1.)
        g[:num,10] = conf if check else .88
    g[:num,11:] = p["color"][ids]
    return g, dict(available=len(p["index"]), stored=num, supported=int((pos>0).sum()),
                   multi=int((pos>=2).sum()), conflicts=int((neg>pos).sum()))


def resolve(old,front,rear,mode):
    """Infer the narrow surface or the neighbouring rear surface from the frozen map alone."""
    z0,c0,_ = old
    zn,cn,an = front
    zf,cf,af = rear
    high = .72 if mode == "strict" else .5
    observed = (zn>0) & (an>=high) & ((z0==0)|(z0>=zn-.1))
    radius = 3 if mode in ("near","strict") else 7
    p = torch.where(observed,zn,torch.inf)
    closest = -F.max_pool2d(-p[:,None],2*radius+1,1,radius)[:,0]
    rear_ok = (zf>0) & (af>=high) & (zf>closest+.10)
    use_back = rear_ok & ((z0 == 0) | ((z0 >= closest-.10) & (z0 < zf-.03)))
    if mode == "front":
        use_back = torch.zeros_like(observed)
    if mode == "uncapped":
        use_back = (zf>0) & (af>=high)
    if mode == "back":
        observed = torch.zeros_like(observed)
    def clear(rgb, alpha):
        return (rgb-.05*(1.-alpha[...,None]))/alpha[...,None].clamp_min(.5)
    z = torch.where(observed,zn,torch.where(use_back,zf,z0))
    color = torch.where(observed[...,None],clear(cn,an),
                        torch.where(use_back[...,None],clear(cf,af),c0))
    return z,color
