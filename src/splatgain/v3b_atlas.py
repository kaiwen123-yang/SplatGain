"""Immutable publication snapshots, stable Gaussian identity, bounded RGB-D support."""
from copy import copy
from dataclasses import dataclass, replace
from collections import deque
import numpy as np
import torch

from .seedmap import SeedMap
from .v3_track_anchor import _validate_pose
from .odometry import transform, xyz


@dataclass(frozen=True)
class Record:
    key: int
    frame: object
    uid: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True)
class Atlas:
    model: SeedMap
    uid: np.ndarray
    owner: np.ndarray
    parent: np.ndarray
    seen: np.ndarray
    next_id: int
    history: tuple
    horizon: int
    key: int = -1
    epoch: int = 0
    edits: int = 0
    pending: object = None

    @classmethod
    def empty(cls, horizon=16, quota=3072):
        if horizon < 1:
            raise ValueError("need positive history")
        return cls(SeedMap(max_additions=quota), *(np.empty(0,np.int64) for _ in range(4)),
                   0, (), horizon)

    def integrate(self, key, frame):
        if key <= self.key or frame.mask is not None:
            raise ValueError("sensor-only, strictly ordered writes required")
        model = copy(self.model)
        trace = []
        report = model.update(frame, association=lambda *x: trace.append(x))
        old, pixels, added = trace[0]
        n = len(added)
        born = np.arange(self.next_id, self.next_id+n, dtype=np.int64)
        seen = np.r_[self.seen, np.full(n, key, np.int64)]
        seen[old] = key
        obs = Record(key, frame, np.r_[self.uid[old], born], np.r_[pixels, added].astype(np.int32))
        return replace(self, model=model, key=key, uid=np.r_[self.uid, born],
                       owner=np.r_[self.owner, np.full(n,key,np.int64)],
                       parent=np.r_[self.parent, np.full(n,-1,np.int64)],
                       seen=seen, next_id=self.next_id+n,
                       history=(*self.history,obs)[-self.horizon:]), report

    def apply(self, model, gather, *, compact=False):
        """Gather maps output rows to parents. First occurrences retain IDs."""
        g = np.asarray(gather, np.int64)
        if (g.ndim != 1 or not len(g) or len(g) != len(model.counts)
                or g.min() < 0 or g.max() >= len(self.uid)
                or self.model.frames != model.frames or self.model.last_time != model.last_time
                or not np.array_equal(self.model.counts[g],model.counts)):
            raise ValueError("invalid lineage or stale edit")
        # The primary segment is the ordered set of survivors, followed by
        # children. This bound also catches a split with no surviving parent.
        counts = np.bincount(g, minlength=len(self.uid))
        survivors = np.flatnonzero(counts)
        n = len(survivors)
        if not np.array_equal(g[:n],survivors) or counts.max() > 2:
            raise ValueError("invalid survivor order")
        origins = self.uid[g[n:]]
        born = np.arange(self.next_id,self.next_id+len(origins),dtype=np.int64)
        uid = np.r_[self.uid[survivors],born]
        parent = np.r_[self.parent[survivors],origins]
        # Preserve source evidence through splits. Remove retired support
        # entries so repeated revisions cannot move a newly recycled row.
        history = []
        direct = compact and self.next_id<=2*len(self.uid)
        if direct:
            # Dense temporary tables are bounded by current row count, even
            # after long runs with many retired IDs (fallback below).
            table=np.full(self.next_id,-1,np.int64)
            table[self.uid]=counts
            located=np.full(self.next_id,-1,np.int64)
        for item in self.history:
            if direct:
                if len(item.uid) and (item.uid.min()<0 or item.uid.max()>=self.next_id):
                    raise ValueError("invalid ID in support ledger")
                c=table[item.uid]
                if (c<0).any():
                    raise ValueError("retired ID in support ledger")
                keep=c!=0
                if len(origins):
                    located[origins]=-1
                    copies=np.flatnonzero(c==2)
                    located[item.uid[copies]]=copies
                    found=located[origins]
                    ok=found>=0
                    history.append(replace(item,uid=np.r_[item.uid[keep],born[ok]],
                                           pixels=np.r_[item.pixels[keep],item.pixels[found[ok]]]))
                else:
                    history.append(replace(item,uid=item.uid[keep],pixels=item.pixels[keep]))
                continue
            idx = np.searchsorted(self.uid,item.uid)
            if not np.array_equal(self.uid[idx],item.uid):
                raise ValueError("retired ID in support ledger")
            keep = counts[idx] != 0
            if len(origins):
                order = np.argsort(item.uid)
                pos = np.searchsorted(item.uid[order],origins)
                ok = pos < len(order)
                ok[ok] = item.uid[order[pos[ok]]] == origins[ok]
                extra = order[pos[ok]]
                history.append(replace(item, uid=np.r_[item.uid[keep],born[ok]],
                                       pixels=np.r_[item.pixels[keep],item.pixels[extra]]))
            else:
                history.append(replace(item,uid=item.uid[keep],pixels=item.pixels[keep]))
        return replace(self, model=model, uid=uid, parent=parent, owner=self.owner[g],
                       seen=self.seen[g], next_id=self.next_id+len(born), history=tuple(history),
                       edits=self.edits+1)

    def revise(self, updates, policy='fixed'):
        """Apply independent current anchor revisions, never a single global drag."""
        if policy not in ('fixed','rigid','write'):
            raise ValueError('unknown anchor policy')
        active = {r.key for r in self.history}
        accepted = {i:T for i,T in updates.items() if i in active}
        for T in accepted.values():
            _validate_pose(T)
        stats = dict(requested=len(updates), outside=len(updates)-len(accepted),
                     revised=0, owners=0, mixed=0)
        if not accepted or policy=='write':
            return self, stats
        model = copy(self.model)
        f = model.field
        center = f.center.numpy().copy()
        axes = f.orientation.numpy().copy()
        hist = []
        for item in self.history:
            if item.key not in accepted:
                hist.append(item)
                continue
            old = item.frame
            T = accepted[item.key]
            delta = T @ np.linalg.inv(old.pose)
            owned = np.flatnonzero(self.owner == item.key)
            axes[owned] = delta[:3,:3] @ axes[owned]
            if policy == 'rigid':
                center[owned] = transform(center[owned], delta)
            else:
                rows = np.searchsorted(self.uid, item.uid)
                if not np.array_equal(self.uid[rows],item.uid):
                    raise ValueError('stale support')
                y,x = np.unravel_index(item.pixels,old.size)
                local = xyz(np.c_[x,y],old.depth[y,x],old.K)
                center[rows] += (transform(local,T)-transform(local,old.pose))/model.counts[rows,None]
                # The fixed-association mean changes exactly by this difference.
                # Learned centre offsets remain in world axes.
                stats['mixed'] += int((model.counts[rows]>1).sum())
            hist.append(replace(item,frame=replace(old,pose=T.copy())))
            stats['owners'] += len(owned)
            stats['revised'] += 1
        model.field = replace(f, center=torch.from_numpy(center),orientation=torch.from_numpy(axes))
        return replace(self,model=model,epoch=self.epoch+1,history=tuple(hist)), stats

    def audit(self):
        if len(self.history)>self.horizon or not np.all(np.diff(self.uid)>0):
            raise ValueError("history or identity invariant")
        if len(self.uid) and self.uid[-1] >= self.next_id:
            raise ValueError("identity reused")
        if not all(len(x)==len(self.model.counts) for x in (self.uid,self.seen,self.parent,self.owner)):
            raise ValueError('broken row identity')
        if np.any(self.parent>=self.uid) or np.any(self.seen<self.owner):
            raise ValueError('lineage order')
        for obs in self.history:
            if not np.array_equal(self.uid[np.searchsorted(self.uid, obs.uid)], obs.uid):
                raise ValueError('retired identity')
        return dict(points=len(self.uid), retired=self.next_id-len(self.uid),
                    support=sum(len(x.uid) for x in self.history), active=len(self.history))


class WindowReplay:
    """Exact replay of the active window from one frozen prefix. Seed-only control."""
    def __init__(self, initial):
        if initial.key != -1:
            raise ValueError('requires empty prefix')
        self.prefix = replace(initial, horizon=1)
        self.frames = deque()
        self.atlas = initial

    def push(self, key, frame, changes):
        current = self.atlas
        if current.edits:
            raise ValueError("replay cannot silently discard learned edits")
        affected = {k for k,_ in self.frames}.intersection(changes)
        if affected:
            self.frames = deque((k,replace(f,pose=changes[k]) if k in affected else f)
                                for k,f in self.frames)
            current = replace(self.prefix, next_id=current.next_id, history=(),
                              horizon=current.horizon, epoch=current.epoch+1)
            for k,f in self.frames:
                current, _ = current.integrate(k,f)
        self.frames.append((key,frame))
        if len(self.frames)>current.horizon:
            k,f = self.frames.popleft()
            # Preserve the currently assigned IDs of the prefix at eviction.
            prefix, _ = self.prefix.integrate(k,f)
            self.prefix = replace(prefix, uid=current.uid[:len(prefix.uid)], history=(),
                                  next_id=current.next_id)
        self.atlas, report = current.integrate(key,frame)
        report.update(replayed=len(current.history) if affected else 0, revised=len(affected),
                      outside=len(changes)-len(affected))
        return self.atlas, report
