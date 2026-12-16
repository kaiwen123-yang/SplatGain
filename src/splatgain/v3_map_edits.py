"""One bounded sensor-only edit pass followed by D6/D7 window fitting."""
import numpy as np
import torch

from .v3_map import render


def split_axes(p, selected):
    """Child centres symmetric along the first principal axis, smaller footprints."""
    w, x, y, z = torch.nn.functional.normalize(p["quat"][selected], dim=-1).unbind(-1)
    axis = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
    offset = .6*axis*p["log_scale"][selected, :1].exp()
    # Conserve mixture centroid and axial second moment for equal child masses.
    next_log = p["log_scale"][selected].clone()
    next_log[:, 0] += np.log(.8)
    return offset, next_log


@torch.no_grad()
def merges(p, keep):
    """At most one aligned, similar-colour pair per 4 mm voxel."""
    indices = torch.nonzero(keep).flatten()
    vox = torch.floor(p["center"][indices]/.004).long()
    # Dynamic stride prevents collisions for signed coordinates.
    vox = vox-vox.amin(0)
    extent = vox.amax(0)+1
    keys = (vox[:, 0]*extent[1]+vox[:, 1])*extent[2]+vox[:, 2]
    order = keys.argsort(stable=True)
    filled = keys[order]
    anchor = torch.ones_like(filled, dtype=torch.bool)
    anchor[1:] = filled[1:] != filled[:-1]
    pairs = torch.nonzero(anchor[:-1] & ~anchor[1:]).flatten()
    a, b = indices[order[pairs]], indices[order[pairs+1]]
    similar = (p["rgb"][a]-p["rgb"][b]).abs().amax(1) < .12
    aligned = (p["quat"][a]*p["quat"][b]).sum(1).abs() > .96
    return a[similar & aligned], b[similar & aligned]


@torch.no_grad()
def propose(p, window, budget):
    """Six spread-out historical keyframes. Newborns from reliable missing rays."""
    from scipy.spatial.transform import Rotation
    if budget <= 0:
        return None
    indices = np.linspace(0, len(window.K)-1, min(6, len(window.K)), dtype=int).tolist()
    sample = window.sample(indices)
    _, moment, alpha = render(p, sample)
    z = sample.z
    gap = moment/alpha.clamp_min(.1)-z
    use = (z >= .12) & (z <= 8) & ((alpha < .45) | (gap > .10))
    # One candidate per 4x4 patch on the original integration lattice.
    j, y, x = torch.nonzero(use[:, 1::4, 1::4], as_tuple=True)
    if len(j) == 0:
        return None
    k = min(budget, len(j))
    choice = ((torch.arange(k, device=z.device)+.5)*len(j)/k).long()
    j, y, x = j[choice], 1+4*y[choice], 1+4*x[choice]
    d = z[j, y, x]
    T, K = sample.T[j], sample.K[j]
    q = torch.stack(((x-K[:, 0, 2])/K[:, 0, 0], (y-K[:, 1, 2])/K[:, 1, 1],
                     torch.ones_like(d)), -1)*d[:, None]
    local = q-T[:, :3, 3]
    center = torch.bmm(local[:, None], T[:, :3, :3]).squeeze(1)
    orientation = sample.T[:, :3, :3].cpu().numpy().transpose(0, 2, 1)
    quat = Rotation.from_matrix(orientation).as_quat()[:, [3, 0, 1, 2]]
    width = 1.6*d/torch.sqrt(K[:, 0, 0]*K[:, 1, 1])
    new = dict(center=center, quat=z.new_tensor(quat)[j],
               log_scale=(width[:, None]*z.new_tensor([1., 1., .18])).log(),
               opacity_logit=torch.full_like(d, .5), rgb=sample.rgb[j, y, x])
    sources = np.column_stack((sample.uid[j.cpu().numpy()], x.cpu().numpy(), y.cpu().numpy()))
    return new, sources


@torch.no_grad()
def restructure(p, counts, ev, window, variant="all"):
    """Limit split and birth opportunities to reclaimed slots on a fixed prefix.

    An ablated operation never donates its slots to the other operation. IDs
    after compaction are for SeedMap interoperability. The numerical sidecar
    maps each row to a unique stable identity in this intervention.
    """
    if variant not in ("all", "nosplit", "nobirth", "noprune", "nomerge"):
        raise ValueError("unknown structural ablation")
    old_n = len(counts)
    if not old_n:
        raise ValueError("need a nonempty map")
    p = {k: x.clone() for k, x in p.items()}
    prune = (ev.free >= 3) & (ev.free > 3*ev.support)
    if bool(prune.all()):
        prune.zero_()
    a, b = merges(p, ~prune)
    remove = prune.clone()
    remove[b] = True
    slots = min(int(remove.sum()), 3072)
    split_ok = (ev.boundary >= 2) & (ev.support >= 3) & (ev.free < 2) & ~remove
    split_ok[a] = False
    rank = ev.boundary/(ev.support+1)
    order = rank.argsort(descending=True, stable=True)
    selected = order[split_ok[order]][:slots//2]
    # Freeze split and addition candidates before modifying parent rows.
    proposal = propose(p, window, slots-len(selected)) if variant != "nobirth" else None
    if variant == "noprune":
        prune.zero_()
    if variant == "nomerge":
        a, b = a[:0], b[:0]
    if variant == "nosplit":
        selected = selected[:0]
    remove = prune.clone()
    remove[b] = True
    # In ablations, reduced reclamation cannot increase the original point count.
    capacity = int(remove.sum())
    selected = selected[:capacity]
    n_split = len(selected)
    remaining = capacity-n_split
    if proposal is None or remaining == 0:
        extra = {k: x[:0] for k, x in p.items()}
        sources = np.empty((0, 3), np.int64)
    else:
        extra = {k: x[:remaining] for k, x in proposal[0].items()}
        sources = proposal[1][:remaining]
    for name in ("center", "rgb", "log_scale"):
        p[name][a] = (p[name][a]+p[name][b])*.5
    alpha = p["opacity_logit"].sigmoid()
    p["opacity_logit"][a] = torch.logit(1-(1-alpha[a])*(1-alpha[b]), eps=1.e-5)
    offset, child_scale = split_axes(p, selected)
    p["log_scale"][selected] = child_scale
    p["opacity_logit"][selected] = torch.logit(1-torch.sqrt(1-alpha[selected]), eps=1.e-5)
    child = {k: x[selected].clone() for k, x in p.items()}
    p["center"][selected] -= offset
    child["center"] += offset
    updated = {k: torch.cat((x[~remove], child[k], extra[k])) for k, x in p.items()}
    keep_np = (~remove).cpu().numpy()
    split_np = selected.cpu().numpy()
    n_birth = len(sources)
    # Keep the larger support count for merged rows, since views may overlap.
    fused = counts.copy()
    ai, bi = a.cpu().numpy(), b.cpu().numpy()
    fused[ai] = np.maximum(counts[ai], counts[bi])
    next_counts = np.concatenate((fused[keep_np], fused[split_np], np.ones(n_birth, np.int64)))
    info = dict(pruned=int(prune.sum()), merged=len(a), split=n_split, born=n_birth)
    identity = dict(stable=np.r_[np.flatnonzero(keep_np), old_n+np.arange(n_split+n_birth)],
                    split_parent=split_np, merge_pairs=np.column_stack((ai, bi)),
                    birth_frame_xy=sources, pruned=np.flatnonzero(prune.cpu().numpy()))
    if len(next_counts) > old_n or len(next_counts) != len(updated["center"]):
        raise RuntimeError("point accounting failed")
    return updated, next_counts, identity, info
