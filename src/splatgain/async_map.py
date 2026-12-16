"""Experimental RGB-D publication, versioned edits and a bounded render consumer."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from threading import Condition, Lock
from time import perf_counter_ns

import numpy as np

from .publish import Publisher


class Consumer:
    """One active render and one waiting slot. No implicit drops of input frames."""
    def __init__(self, channel, renderer):
        self.channel = channel
        self.renderer = renderer
        self.condition = Condition()
        self.queued = None
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.task = self.pool.submit(self._run)

    def submit(self, snapshot, item, pose, row):
        with self.condition:
            if self.closed:
                raise RuntimeError("consumer closed")
            if self.queued is not None:
                old = self.queued[-1]
                old.update(output="replaced", discarded=perf_counter_ns())
            row.update(enqueue=perf_counter_ns(), output="waiting")
            self.queued = snapshot, item, pose, row
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.queued is not None)
                if self.queued is None:
                    return
                snapshot, item, pose, row = self.queued
                self.queued = None
            # Prefer the same frame's refinement if it has already arrived.
            # Never render a newer frame under an older request's camera.
            version = self.channel.read(snapshot.frame) or snapshot
            row.update(read=perf_counter_ns(), refined=int(version.refined))
            image = self.renderer(version.field, item.K, pose, item.depth.shape)[0]
            if image.shape != (*item.depth.shape, 6) or not np.isfinite(image).all():
                raise ValueError("incomplete render")
            rgb = np.ascontiguousarray(image[..., :3])
            z = np.ascontiguousarray(image[..., 5])
            if (z < 0).any():
                raise ValueError("negative surface depth")
            # Both output buffers are now readable by this consumer.
            row.update(render=perf_counter_ns(), output="complete",
                       superseded=int(self.channel.read(snapshot.frame) is None))
            valid = item.depth > 0
            row.update(sensor10=int((valid & (z > 0) & (np.abs(z-item.depth) <= .1)).sum()),
                       rgb_mse=float(np.mean(np.square(rgb - item.rgb))))

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.pool.shutdown(wait=True)
        self.task.result()


def _array_fields(mapper):
    return {k: v.numpy() for k, v in vars(mapper.field).items()}


def _expire(mapper, engine):
    from .duration import advance
    import torch
    if engine.life != "middle2" or mapper.frames != 3*engine.index+3:
        raise ValueError("requires a complete fixed-duration batch")
    field, active, retired, _ = advance(engine.active, engine.index, _array_fields(mapper),
                                        mapper.counts, None, "middle2")
    engine.active = active
    if retired:
        mapper.field = replace(mapper.field, log_scale=torch.from_numpy(field["log_scale"]))
    return retired


class AsyncMap:
    """Single fusion writer. A private copy-on-write branch may refine one current input."""
    def __init__(self, stream, engine, renderer, *, asynchronous):
        if engine is not None and engine.life != "middle2":
            raise ValueError("only fixed two-batch edits have a deterministic expiry")
        self.stream, self.engine, self.asynchronous = stream, engine, asynchronous
        self.channel = Publisher()
        self.consumer = Consumer(self.channel, renderer)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = self.pending = self.carry = None
        self.lock = Lock()

    def _refine(self, branch, engine, item, pose, base, row):
        row["start_edit"] = perf_counter_ns()
        event = engine.update(branch, item, pose)
        row["end_edit"] = perf_counter_ns()
        if event is None or event["retired"]:
            raise ValueError("unexpected second expiry")
        row.update(actions=event["actions"], cohort=event["cohort"], selected=len(event["groups"]),
                   changed=event["changed"])
        with self.lock:
            if self.pending is not base:
                row.update(edit="expired")
                return None
            updated = self.channel.refine(base, _array_fields(branch))
            if updated is None:
                raise RuntimeError("version drift")
            self.stream.mapper.field = branch.field
            self.engine = engine
            self.carry = (updated, row)
            self.pending = None
            row.update(edit="committed", commit=updated.published_ns, committed_version=updated)
            return updated

    def push(self, frame, item, row):
        """Invalidate obsolete edits just before advancing fusion, after packet decoding."""
        with self.lock:
            self.pending = None
            carry = self.carry
            self.carry = None
        row["start_push"] = perf_counter_ns()
        result = self.stream.push(item)
        row.update(end_push=perf_counter_ns(), edit="none")
        if not result["committed"]:
            row.update(output="lost", reason=result["status"])
            return None
        mapper = self.stream.mapper
        if carry is not None:
            snapshot, old = carry
            n = len(snapshot.field["ids"])
            fields = _array_fields(mapper)
            for k in ("ids", "log_scale", "orientation", "opacity_logit"):
                if not np.array_equal(fields[k][:n], snapshot.field[k]):
                    raise ValueError("committed edit missing in next fusion")
            old["carried"] = 1
        pose = np.asarray(result["pose"])
        decide = self.engine is not None and len(self.engine.window) == 2
        row["retired"] = _expire(mapper, self.engine) if decide else 0
        base = self.channel.publish(frame, item.time, _array_fields(mapper))
        row.update(preview=base.published_ns, points=len(base.field["ids"]))
        if not decide or self.asynchronous:
            self.consumer.submit(base, item, pose, row)
        if decide:
            # The mapper allocates new tensors/counts for the next push. The editor
            # replaces tensors and creates fresh history entries, never mutating old ones.
            engine = copy(self.engine)
            engine.window, engine.active = self.engine.window.copy(), self.engine.active.copy()
            branch = copy(mapper)
            # While waiting, commit the no-edit transition as the fallback. The cohort
            # cannot be proposed again. Expiry was applied before publication in both paths.
            self.engine.first = len(base.field["ids"])
            self.engine.index += 1
            self.engine.window.clear()
            if self.future is not None:
                if not self.future.done():
                    row["edit"] = "busy"
                    return base
                self.future.result()
            self.pending = base
            args = (branch, engine, item, pose, base, row)
            if self.asynchronous:
                self.future = self.pool.submit(self._refine, *args)
            else:
                refined = self._refine(*args)
                self.consumer.submit(refined, item, pose, row)
        elif self.engine is not None:
            if self.engine.update(mapper, item, pose) is not None:
                raise ValueError("unexpected early decision")
        return base

    def close(self):
        self.pool.shutdown(wait=True)
        self.consumer.close()
        if self.future is not None:
            self.future.result()
