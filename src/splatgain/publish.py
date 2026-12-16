"""Experimental single-map publisher. Snapshots are immutable and readers never hold the writer."""
from dataclasses import dataclass
from threading import Condition
from time import perf_counter_ns
from types import MappingProxyType
from typing import Mapping

import numpy as np


@dataclass(frozen=True, eq=False)
class Snapshot:
    frame: int
    sensor_time: float
    refined: bool
    published_ns: int
    field: Mapping[str, np.ndarray]


def _freeze(field, previous=None):
    n = len(field["ids"])
    shapes = dict(ids=(n,), center=(n, 3), rgb=(n, 3), log_scale=(n, 3),
                  orientation=(n, 3, 3), opacity_logit=(n,))
    out = {}
    for name, shape in shapes.items():
        a = np.asarray(field[name])
        kind = "iu" if name == "ids" else "f"
        if a.shape != shape or a.dtype.kind not in kind or not np.isfinite(a).all():
            raise ValueError("invalid Gaussian field")
        if previous is not None and name in ("ids", "center", "rgb"):
            if a.dtype != previous[name].dtype or not np.array_equal(a, previous[name]):
                raise ValueError("different fused base")
            out[name] = previous[name]
        else:
            # A read-only view of a mutable source can still drift after publication.
            out[name] = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(shape)
    return MappingProxyType(out)


class Publisher:
    """One current version. A newer frame invalidates unfinished refinements."""
    def __init__(self):
        self._ready = Condition()
        self._latest = None

    def publish(self, frame, sensor_time, field):
        if type(frame) is not int or frame < 1 or not np.isfinite(sensor_time):
            raise ValueError("invalid sensor version")
        frozen = _freeze(field)
        with self._ready:
            last = self._latest
            if last and (frame <= last.frame or sensor_time <= last.sensor_time):
                raise ValueError("non-increasing sensor version")
            self._latest = Snapshot(frame, sensor_time, False, perf_counter_ns(), frozen)
            self._ready.notify_all()
            return self._latest

    def refine(self, base, field):
        """Return None for an expired, duplicate or foreign proposal."""
        with self._ready:
            if base is None or self._latest is not base or base.refined:
                return None
        frozen = _freeze(field, base.field)
        with self._ready:
            if self._latest is not base:
                return None
            self._latest = Snapshot(base.frame, base.sensor_time, True, perf_counter_ns(), frozen)
            self._ready.notify_all()
            return self._latest

    def read(self, frame, *, refined=False, timeout=0.):
        """Wait at most timeout seconds for exactly frame. Never substitute a future input."""
        if type(frame) is not int or frame < 1 or not np.isfinite(timeout) or timeout < 0:
            raise ValueError("invalid read request")
        def done():
            current = self._latest
            return current is not None and (current.frame > frame or
                    (current.frame == frame and (not refined or current.refined)))
        with self._ready:
            if not self._ready.wait_for(done, timeout) or self._latest.frame != frame:
                return None
            return self._latest


def expiring_preview(mapper, policy):
    """For fixed two-batch widening only, undo expired scales before releasing a preview."""
    from .duration import advance

    if (policy.life != "middle2" or not 0 <= len(policy.window) < 3
            or mapper.frames != policy.index * 3 + len(policy.window) + 1):
        raise ValueError("requires the fixed two-batch policy before update")
    field = {k: v.numpy() for k, v in vars(mapper.field).items()}
    if len(policy.window) < 2:
        return field, 0
    # Fixed expiry uses no observation. Keep the policy's active list untouched so
    # StreamPolicy.update can independently perform and verify the real transition.
    restored, _, count, _ = advance(policy.active, policy.index, field, mapper.counts, None, "middle2")
    return restored, count
