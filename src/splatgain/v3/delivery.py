"""Bounded asynchronous refinement and immutable version handoff."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter


class Publisher:
    """One outstanding job per queue. Reject an edit when a newer write begins."""

    def __init__(self, initial):
        self.guard = Lock()
        self.state, self.memory = initial, None
        self.version = -1
        self.refined = False
        self.events = []
        self.ready = []
        self.refiner = ThreadPoolExecutor(1)
        self.consumer = ThreadPoolExecutor(1)
        self.jobs = {}
        self.start = perf_counter()

    def now(self):
        return 1000*(perf_counter()-self.start)

    def begin(self, index):
        with self.guard:
            if index <= self.version:
                raise ValueError('out-of-order write')
            previous = self.state, self.memory
            self.version, self.refined = index, False
            return previous

    def publish(self, index, state):
        with self.guard:
            if index != self.version:
                raise ValueError('obsolete base')
            self.state = state

    def claim(self, index, state, memory, expires):
        with self.guard:
            if self.version != index:
                return 'stale'
            if self.now() > expires:
                return 'expired'
            self.state, self.memory, self.refined = state, memory, True
            return 'committed'

    def submit(self, name, index, arrival, task, **extra):
        """No unbounded work queue and no hidden replacement of dropped jobs."""
        pool = {'edit': self.refiner, 'render': self.consumer}[name]
        stamp = dict(kind=name, index=index, due_ms=arrival, launch_ms=self.now(), **extra)
        self.events.append(stamp)
        prior = self.jobs.get(name)
        if prior is not None:
            if not prior.done():
                stamp.update(status='busy')
                return False
            prior.result()

        def execute():
            stamp['start_ms'] = self.now()
            try:
                stamp.update(task())
            except Exception as exc:
                stamp.update(status='error', error=type(exc).__name__)
                raise
            finally:
                stamp.update(done_ms=self.now())
                stamp.update(latency_ms=stamp['done_ms']-arrival)
        self.jobs[name] = pool.submit(execute)
        return True

    def render(self, arrival, draw):
        with self.guard:
            index, m, refined = self.version, self.state, self.refined

        def work():
            info = draw(m)
            with self.guard:
                done = self.now()
                self.ready.append((done, index, refined, m))
            return dict(status='delivered', available_ms=done, **info)
        return self.submit('render', index, arrival, work, refined=int(refined))

    def finish(self):
        self.refiner.shutdown(wait=True)
        self.consumer.shutdown(wait=True)
        for job in self.jobs.values():
            job.result()

    def visible(self, deadline):
        for item in reversed(self.ready):
            if item[0] <= deadline:
                return item
        return None
