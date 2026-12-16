"""Sensor-only sparse training packets and hard topology write-through for SeedMap."""
from copy import copy
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch

from .anisotropic import Gaussians
from .seedmap import SeedMap
from .stream import read_frames
from .v3.tum import pairs, role
from .v3_learn import proposal, split, raster

TRAIN = ('2_xyz', '2_desk', '3_long_office_household')
DEV = ('1_desk', '1_xyz', '1_desk2', '1_room')
MAX_SITES = (8192-1)//5


def guard(scene, train):
    if scene not in (TRAIN if train else DEV):
        raise ValueError('unknown or forbidden space for this role')


def sensor_stream(folder, scene, track, *, train):
    """Match every sensor timestamp; never sample query pixels, reference or failed frames."""
    from experiments.s7_cross import low
    guard(scene, train)
    root = Path(folder)/('rgbd_dataset_freiburg'+scene)
    if root.resolve().name != root.name:
        raise ValueError('unexpected scene alias')
    packets, _ = pairs(root)
    with Path(track).open(encoding='utf8') as f:
        rows = csv.DictReader(f)
        for i,(t,d,entry) in enumerate(packets):
            if role(i,40) == 'query':
                continue
            line = next(rows, None)
            if line is None or (i,t,d) != (int(line['index']),float(line['rgb_time']),float(line['depth_time'])):
                raise ValueError('track must cover exactly the causal sensor split')
            if i%8 == 0:
                pose = line['T_wc']
                yield i, low(next(read_frames([entry], root)), np.array(json.loads(pose))) if pose else None
        if next(rows, None) is not None:
            raise ValueError('trailing track rows')


def packed(field):
    return torch.cat((field.center, field.orientation.flatten(1), field.log_scale,
                      field.opacity_logit[:, None], field.rgb), 1)


def project(p, view):
    xyz = (p[:, :3].numpy()-view.pose[:3, 3]) @ view.pose[:3, :3]
    uvz = xyz @ view.K.T
    return uvz[:, :2] / np.maximum(uvz[:, 2:], .05), xyz[:, 2]


def choose(p, view, n_old, sites):
    """Equal-rank raster stratification over old and new. No query/object mask."""
    uv, z = project(p, view)
    h, w = view.size
    visible = (z>.05) & (uv[:, 0]>=0) & (uv[:, 0]<w) & (uv[:, 1]>=0) & (uv[:, 1]<h)
    ids = np.flatnonzero(visible)
    if len(ids)<sites:
        raise ValueError('too few projected active sites')
    old, born = ids[ids<n_old], ids[ids>=n_old]
    budget = max(min(len(born), sites//2), sites-len(old))
    def sample(index, m):
        if not m:
            return index[:0]
        u,v = uv[index].T
        ordered = index[np.lexsort((u,v.astype(int)))]
        return ordered[((np.arange(m)+.5)*len(index)/m).astype(int)]
    rows = np.r_[sample(old, sites-budget),sample(born, budget)]
    u,v = uv[rows].T
    return rows[np.lexsort((v,u.astype(int)//8,v.astype(int)//8))]


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def visibility(p, ids, frame, k=16):
    """Freeze up to k nearest projected neighbours around each 2x2 stencil.

    Prefix and suffix are separately depth-sorted, premultiplied and exclude
    the edited Gaussian. An off-screen stencil contributes exactly zero loss.
    """
    from scipy.spatial import cKDTree
    uv,z = project(p, frame)
    h,w = frame.size
    K = frame.K
    centers = uv[ids]
    pix = np.floor(centers).astype(int)[:, None] + [[0,0],[1,0],[0,1],[1,1]]
    x,y = pix.transpose(2, 0, 1)
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)&(z[ids,None]>.05)
    x,y = np.clip(x,0,w-1),np.clip(y,0,h-1)
    # Backproject neighbour tangents with a fronto-parallel fallback at depth edges.
    xy = np.stack((x[:, 0],y[:, 0]), 1)[:, None] + [[-1,0],[1,0],[0,-1],[0,1]]
    xy = np.clip(xy, [0,0], [w-1,h-1])
    depths = frame.depth[xy[...,1],xy[...,0]]
    xyz = np.concatenate((xy,np.ones_like(depths)[...,None]),-1) @ np.linalg.inv(K).T * depths[...,None]
    normals = np.cross(xyz[:,1]-xyz[:,0], xyz[:,3]-xyz[:,2])
    norm = np.linalg.norm(normals, axis=1)
    valid = (norm>1e-9)&(depths.min(1)>.12)&(np.ptp(depths,axis=1)<.08)
    normals[~valid] = [0,0,1]
    normals[valid] /= norm[valid, None]
    obs = np.concatenate((frame.rgb[y,x],frame.depth[y,x,None]),-1)
    data = dict(T=tensor(frame.pose), lens=tensor([K[0,0],K[1,1],K[0,2],K[1,2]]),
                uv=tensor(pix), obs=tensor(obs), inside=tensor(inside), normal=tensor(normals))
    keep = np.flatnonzero((z>.05)&(uv[:,0]>-8)&(uv[:,1]>-8)&(uv[:,0]<w+8)&(uv[:,1]<h+8))
    if not len(keep):
        data.update(pre=torch.zeros(len(ids), 4, 5), post=torch.zeros(len(ids), 4, 5))
        return data
    idx = keep[cKDTree(uv[keep]).query(centers,k=list(range(1,min(k+1,len(keep))+1)))[1]]
    order = np.lexsort((idx,z[idx]),axis=1)
    idx = np.take_along_axis(idx,order,1)
    # Sort ties by stable SeedMap row ID, like the full rasterizer.
    earlier = (z[idx]<z[ids,None]) | ((z[idx]==z[ids,None])&(idx<ids[:,None]))
    count = idx.shape[1]
    v = dict(data, uv=data['uv'].repeat_interleave(count, 0))
    a = raster(p[idx.ravel()], v).reshape(len(ids), count, 4, 5)
    def reduce(mask):
        s = a * torch.from_numpy(mask[:, :, None, None])
        tr = torch.cumprod(1-s[..., 4:], dim=1)
        return s[:, 0] + (s[:, 1:]*tr[:, :-1]).sum(1)
    data.update(pre=reduce(earlier), post=reduce(~earlier & (idx!=ids[:,None])))
    return data


def packet(before, trial, current, history, sites=MAX_SITES, future=None):
    """Snapshot after default fusion, while the actual write is still reversible."""
    p = packed(trial.field)
    ids = choose(p, current, len(before.counts), sites)
    born = ids>=len(before.counts)
    n = trial.counts[ids]
    new_obs = np.ones(len(n), dtype=bool)
    new_obs[~born] = before.counts[ids[~born]] != n[~born]
    meta = tensor(np.stack((born,np.log1p(n),new_obs/n),1))
    sensor = dict(p=p[ids], ids=torch.from_numpy(ids), meta=meta,
                  cur=visibility(p,ids,current), old=visibility(p,ids,history))
    if future is None:
        return sensor
    if not history.time < current.time < future.time:
        raise ValueError('future supervision must follow the input')
    return sensor, visibility(p,ids,future)


def subset(x, ids):
    return {k:(subset(v,ids) if isinstance(v,dict) else v if k in ('T','lens') else v[ids])
            for k,v in x.items()}


def move(x, device):
    return {k:(move(v,device) if isinstance(v,dict) else v.to(device)) for k,v in x.items()}


def select(n, tokens, phase=0.):
    m = (tokens-1)//5
    if not 0 <= phase < 1 or m>n or m<5:
        raise ValueError('invalid token or offset budget')
    return ((torch.arange(m,dtype=torch.float64)+phase)*n/m).long()


def write(trial, sample, update, *, max_splits=256, compact=False):
    """Atomically return a new SeedMap. Reindex storage after hard drop/split.

    Persistent IDs for stateful clients are returned separately as a gather
    from the previous trial, with each split child carrying the parent's ID.
    """
    if not all(torch.isfinite(v).all() for v in (
            update.pose,update.propagation,update.joint,update.gains)):
        raise ValueError('nonfinite commit')
    return write_ready(trial,sample,proposal(sample,update).detach().cpu(),
                       update.logits.detach().cpu(),max_splits=max_splits,compact=compact)


def write_ready(trial,sample,new,logits,*,max_splits,compact=False):
    """Same atomic checks for a batch of already reprojected proposals."""
    action = logits.argmax(1).cpu()
    ids = sample['ids'].cpu()
    if len(ids.unique()) != len(ids) or len(ids)==0 or int(ids.max())>=len(trial.counts) or int(ids.min())<0:
        raise ValueError('invalid site identities')
    if compact:
        current = packed(Gaussians(**{k:v[ids] for k,v in vars(trial.field).items()}))
    else:
        original = packed(trial.field)
        current = original[ids]
    if not torch.equal(sample['p'].cpu(),current):
        raise ValueError('stale edit coordinates')
    if not torch.isfinite(new).all() or not torch.isfinite(logits).all():
        raise ValueError('nonfinite commit')
    winners = torch.nonzero(action==3).flatten()
    if len(winners)>max_splits:
        margin = (logits[:,3]-logits[:,:3].amax(1)).detach().cpu()
        order = torch.argsort(margin[winners],descending=True,stable=True)
        action[winners[order[max_splits:]]] = 1
    kept = torch.ones(len(trial.counts),dtype=torch.bool)
    kept[ids[action==2]] = False
    split_ids = ids[action==3]
    a,b = split(new[action==3])
    survivors = kept.nonzero().flatten()
    gather = torch.cat((survivors,split_ids))
    model = copy(trial)
    model.counts = trial.counts[gather.numpy()]
    if compact:
        # Only pack touched parameters. Gather each full attribute exactly once.
        touched = torch.cat((ids[action==1],split_ids))
        dst = torch.cat((torch.searchsorted(survivors,touched),torch.arange(len(survivors),len(gather))))
        edits = torch.cat((new[action==1],a,b))
        attrs = dict(center=edits[:,:3],orientation=edits[:,3:12].reshape(-1,3,3),
                     log_scale=edits[:,12:15],opacity_logit=edits[:,15],rgb=edits[:,16:])
        data = {}
        for k,v in attrs.items():
            data[k] = getattr(trial.field,k).index_select(0,gather)
            data[k][dst] = v
        model.field = Gaussians(ids=torch.arange(len(gather)),**data)
    else:
        original[ids[action==1]] = new[action==1]
        original[split_ids] = a
        out = torch.cat((original[kept],b))
        model.field = Gaussians(torch.arange(len(out)),out[:, :3].contiguous(),
                                out[:,3:12].reshape(-1,3,3).contiguous(),out[:,12:15].contiguous(),
                                out[:,15].contiguous(),out[:,16:].contiguous())
    return model,gather,dict(keep=int((action==0).sum()),edited=int((action==1).sum()),
                             drop=int((action==2).sum()),split=len(split_ids),
                             rejected_birth=int(((action==2)&(sample['meta'][:,0].cpu()>0)).sum()))


def prefix_hash(track):
    return hashlib.sha256(Path(track).read_bytes()).hexdigest()


def build(folder, scene, track, target, limit=None):
    """Cache loss-only future in a separate key. Intermediate states remain private."""
    guard(scene, True)
    digest = prefix_hash(track)
    target = Path(target)/scene
    target.mkdir(exist_ok=True, parents=True)
    model, history, current, count = SeedMap(max_additions=3072), None, None, 0
    for i,view in sensor_stream(folder,scene,track,train=True):
        if view is None:
            print(scene,i,'tracking failure',flush=True)
            continue
        if current is not None:
            trial = copy(model)
            trial.update(current)
            if history is not None:
                out = target/f'{int(current.uid):06d}.pt'
                if not out.exists():
                    sensor,later = packet(model,trial,current,history,future=view)
                    x = dict(sensor=sensor,supervision=later,scene=scene,source=digest,
                             indices=[int(f.uid) for f in (history,current,view)])
                    torch.save(x, out.with_suffix('.tmp'))
                    out.with_suffix('.tmp').replace(out)
                else:
                    prior = torch.load(out, map_location='cpu', weights_only=True)
                    if prior['source']!=digest:
                        raise ValueError('different track, choose a new cache')
                count += 1
                if count%20==1:
                    print(scene,i,count,'packets',flush=True)
                if limit and count>=limit:
                    break
            model = trial
        history,current = current,view
    print(scene,count,'done',flush=True)
