"""Construct foreground candidates and measured support planes from writing cameras only."""
import torch
from torch.nn import functional as F


def rays(k, h, w, device):
    fx, fy, cx, cy = k
    y,x = torch.meshgrid(torch.arange(h,device=device), torch.arange(w,device=device), indexing="ij")
    return torch.stack([(x-cx)/fx,(y-cy)/fy,torch.ones_like(x)],2)


def dominant(t, k, z):
    """Robust plane estimate, in metres. No object labels or world-up assumption."""
    n,h,w = z.shape
    d = z[:, 3::7, 3::7].float()*.001
    dirs = rays(k,h,w,t.device)[3::7,3::7].reshape(-1,3)
    xyz = (dirs @ t[:,:3,:3].transpose(1,2))*d.reshape(n,-1,1) + t[:,:3,3][:,None]
    xyz = xyz[((d>=.30)&(d<=5.)).flatten(1)]
    if len(xyz)<96:
        raise ValueError("too few valid surface samples")
    gen = torch.Generator(device=t.device).manual_seed(4827)
    cand = torch.randint(len(xyz),(3,768),device=t.device,generator=gen)
    a,b,c = xyz[cand]
    normal = F.normalize(torch.linalg.cross(b-a,c-a),dim=1)
    good = normal.norm(dim=1) > .99
    pts = xyz[torch.randperm(len(xyz),device=t.device,generator=gen)[:16000]]
    votes = ((pts @ normal.T - (a*normal).sum(1)).abs() < .012).sum(0)*good
    idx = votes.argmax()
    axis = normal[idx]
    origin = a[idx]
    for gate in (.020,.014,.010):
        cloud = xyz[((xyz-origin) @ axis).abs()<gate]
        origin = cloud.mean(0)
        v = cloud-origin
        _, basis = torch.linalg.eigh((v.T @ v).double())
        axis = basis[:,0].float()
    if ((t[:,:3,3]-origin) @ axis).median()<0:
        axis = -axis
    u = F.normalize(basis[:,2].float(),dim=0)
    v = torch.linalg.cross(axis,u)
    basis = torch.stack([u,v,axis],1)
    return origin,basis,float(len(cloud)/len(xyz))


def grid(t,k,z,rgb,origin,basis,spacing=.014):
    """Only directly supported cells may populate the background Gaussian layer."""
    n,h,w = z.shape
    d = z.float()*.001
    unit = rays(k,h,w,t.device)
    rot = t[:,:3,:3].transpose(1,2) @ basis
    r = (unit.reshape(-1,3) @ rot).view(n,h,w,3)
    camera = (t[:,:3,3]-origin) @ basis
    loc = camera[:,None,None,:] + d[...,None]*r
    dz = r[...,2]
    floor_at = camera[:,2,None,None] / (-dz).clamp_min(.02)
    proj = camera[:,None,None,:2]+r[...,:2]*floor_at[...,None]
    # The 1024-square lattice is local to the fitted surface.
    side = 1024
    def cells(x):
        ix = torch.floor(x/spacing).long()+side//2
        inside = ((ix>=0)&(ix<side)).all(-1)
        return ix[...,0].clamp(0,side-1)+side*ix[...,1].clamp(0,side-1),inside
    ids, usable = cells(loc[...,:2])
    known = (d>=.30)&(d<=5.)
    on = usable & known & (loc[...,2].abs()<=.012)
    where = ids[on]
    weight = torch.bincount(where,minlength=side**2).float()
    col = r.new_zeros((side**2,3)).index_add_(0,where,rgb[on].float()/255.)
    measured = weight >= 2
    def pool(value):
        value = value.reshape(side,side,-1).permute(2,0,1)
        return F.avg_pool2d(value,5,1,2).permute(1,2,0).reshape(side**2,-1)
    canvas = pool(col) / pool(weight).clamp_min(.001)
    reliable = pool(weight).flatten() > .15
    visible = usable & known & reliable[ids] & (loc[...,2]>.014) & (loc[...,2]<.60)
    loc_floor,inside = cells(proj)
    plausible = (floor_at>=.30)&(floor_at<=5.) & inside & (dz<-.03) & reliable[loc_floor]
    return dict(unit=unit,valid=known,domain=visible,loc=loc,idx=ids,grid=canvas,weight=weight,
                support=measured,depth=d,plane=floor_at,projected=loc_floor,possible=plausible,side=side,
                spacing=spacing,on=on)


def image_signals(state,rgb):
    """Foreground appearance evidence. Invalid depth is not a free-space observation."""
    c = rgb.float()/255.
    background = state["grid"][state["projected"]]
    contrast = (c-background).abs().mean(-1)
    # Photometric evidence across a three-pixel gap on the native colour grid.
    contrasts = []
    for dim in (1,2):
        left,right = torch.roll(c,3,dim),torch.roll(c,-3,dim)
        local = torch.minimum((c-left).abs().mean(-1),(c-right).abs().mean(-1))
        contrasts.append(torch.relu(local-.35*(left-right).abs().mean(-1)))
    edge = torch.stack(contrasts).amax(0)
    cue = torch.maximum((edge/.12).clamp(0,1), ((contrast-.035)/.13).clamp(0,1))
    return torch.where(state["possible"], cue, (.5+.5*edge).clamp_max(1.))


def plane_field(state,origin,basis,budget):
    from scipy.spatial.transform import Rotation
    selected, = torch.where(state["support"])
    if len(selected)>budget:
        gen = torch.Generator(device=selected.device).manual_seed(294)
        selected = selected[torch.randperm(len(selected),device=selected.device,generator=gen)[:budget]]
    if not len(selected):
        raise ValueError("no measured support cell")
    field = origin.new_zeros((budget,14))
    n = len(selected)
    side,step = state["side"],state["spacing"]
    uv = torch.stack([selected%side,selected//side],1).float()
    points = (uv+.5-side//2)*step
    field[:n,:3] = origin + points @ basis[:,:2].T
    field[n:,:3] = field[0,:3].clone()
    q = Rotation.from_matrix(basis.cpu().numpy()).as_quat()[[3,0,1,2]]
    field[:,3:7] = origin.new_tensor(q)
    scale = step*max(.95, (float(state["support"].sum())/n)**.5)
    field[:,7:9] = scale
    field[:,9] = step*.08
    field[:n,10] = .90
    field[:n,11:] = state["grid"][selected].clamp(0,1)
    return field


def object_samples(t,k,rgb,state,signal,budget):
    i,y,x = torch.where(state["domain"])
    if not len(i):
        return None
    gen = torch.Generator(device=i.device).manual_seed(830)
    if len(i) > 500000:
        take = torch.randperm(len(i),device=i.device,generator=gen)[:500000]
        i,y,x = i[take],y[take],x[take]
    depth = state["depth"][i,y,x]
    rays0 = state["unit"][y,x]
    pos = (t[i,:3,:3] @ rays0[...,None]).squeeze(2)*depth[:,None] + t[i,:3,3]
    return dict(index=i,x=x,y=y,depth=depth,xyz=pos,color=rgb[i,y,x].float()/255.,signal=signal[i,y,x])


def sampled_field(t,k,p,stats,n,kind):
    from scipy.spatial.transform import Rotation
    g = t.new_zeros((n,14))
    g[:,3] = 1.
    g[:,7:10] = .001
    if p is None:
        return g
    support,negative,valid = stats.T
    good = (support+.5)/(support+1.+2.*negative)
    gen = torch.Generator(device=g.device).manual_seed(713)
    rank = torch.rand(len(stats),device=t.device,generator=gen)
    quality = good + .12*(support>=2).float()
    if kind in ("color","slim"):
        quality = .6*quality+.65*p["signal"]
    rank = rank*.32 + quality
    key = (p["xyz"]/.0025).floor().long()
    assert key.abs().amax() < 2**19
    code = (key[:,0]<<40)+(key[:,1]<<20)+key[:,2]
    order = rank.argsort(descending=True,stable=True)
    _, inv = code[order].unique(return_inverse=True)
    j = torch.arange(len(order),device=t.device)
    first = torch.full_like(j,len(j)).scatter_reduce_(0,inv,j,"amin")
    use = first[inv] == j
    sel = torch.cat([order[use],order[~use]])[:n]
    count = len(sel)
    g[:count,:3] = p["xyz"][sel]
    g[count:,:3] = g[0,:3].clone()
    q = Rotation.from_matrix(t[:,:3,:3].cpu().numpy()).as_quat()[:,[3,0,1,2]]
    g[:count,3:7] = t.new_tensor(q)[p["index"][sel]]
    radius = p["depth"][sel] / (.5*(k[0]+k[1]))
    g[:count,7:9] = radius[:,None]*(.55 if kind=="slim" else .98)
    g[:count,9] = radius*.24
    g[:count,10] = .38+.57*good[sel]
    g[:count,11:] = p["color"][sel]
    return g
