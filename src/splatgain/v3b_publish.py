"""One writer, one edit slot, one renderer with latest-only replacement."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import perf_counter


@dataclass(frozen=True, order=True)
class Version:
    key: int
    epoch: int
    edit: int


class Hub:
    """Lock only identity and pointers. Keep at most one pending render.

    New input retires unfinished edits. A changed anchor additionally invalidates
    previous delivered images, including renders still in flight. The same-epoch
    last image is available until its successor has reached the host.
    """
    def __init__(self, initial, clock=perf_counter):
        self._clock = clock
        self._zero = clock()
        self.lock = Lock()
        self.main = initial
        self.version = Version(-1,0,0)
        self.frozen = False
        self.latest = self.pending = None
        self.started = self.closed = False
        self.draw_pool = ThreadPoolExecutor(1)
        self.edit_pool = ThreadPoolExecutor(1)
        self.edit_job = self.draw_job = None
        self.events, self.epochs = [], []
        self.history_peak = 0

    def now(self):
        return (self._clock()-self._zero)*1000

    def snapshot(self, freeze=False):
        with self.lock:
            if freeze:
                if self.frozen:
                    raise RuntimeError('two writers')
                self.frozen = True
            return self.version,self.main

    def publish(self, state):
        with self.lock:
            if (not self.frozen or state.key <= self.version.key or
                    state.epoch < self.version.epoch or self.closed):
                raise RuntimeError('invalid publication')
            if state.epoch != self.version.epoch:
                self.epochs.append((self.now(),state.epoch))
                self.latest = None
            self.main = state
            self.version = Version(state.key,state.epoch,0)
            self.history_peak = max(self.history_peak,len(state.history))
            self.frozen = False
            return self.version

    def unfreeze(self):
        with self.lock:
            self.frozen = False

    def _commit(self, expected, state, expiry):
        with self.lock:
            if self.version.epoch != expected.epoch:
                return 'wrong_anchor'
            if self.frozen or expected != self.version or self.closed:
                return 'obsolete'
            if self.now() > expiry:
                return 'expired'
            if (state.key,state.epoch) != (expected.key,expected.epoch):
                raise ValueError('illegal rebasing')
            self.main = state
            self.version = Version(state.key,state.epoch,expected.edit+1)
            return 'accepted'

    def propose(self, ticket, due, expiry, solve, draw=None, sync=False):
        rec = dict(kind='edit',index=ticket.key,epoch=ticket.epoch,edit=ticket.edit,
                   due=due,start=self.now(),expiry=expiry)
        self.events.append(rec)
        if self.edit_job:
            if not self.edit_job.done():
                rec['status']='busy'
                return
            self.edit_job.result()

        def work():
            candidate, extras = solve()
            rec.update(extras)
            status = self._commit(ticket,candidate,expiry)
            rec.update(status=status,end=self.now())
            if draw is not None and status=='accepted':
                self.request(due,draw,Version(ticket.key,ticket.epoch,ticket.edit+1))
        if sync:
            work()
        else:
            self.edit_job=self.edit_pool.submit(work)

    def request(self, due, draw, expected):
        with self.lock:
            rec = dict(kind='render',index=expected.key,epoch=expected.epoch,
                       edit=expected.edit,due=due,requested=self.now())
            self.events.append(rec)
            if self.closed or self.version != expected:
                rec['status']='obsolete'
                return
            if self.pending:
                self.pending[2]['status']='superseded'
            self.pending=(self.main.model,draw,rec)
            if not self.started:
                if self.draw_job:
                    self.draw_job.result()
                self.started=True
                self.draw_job=self.draw_pool.submit(self._drain)

    def _drain(self):
        while True:
            with self.lock:
                if self.pending is None:
                    self.started=False
                    return
                m,draw,rec=self.pending
                self.pending=None
                rec['start']=self.now()
            image, stats=draw(m)
            with self.lock:
                rec.update(stats)
                rec['end']=self.now()
                if rec['epoch']!=self.version.epoch:
                    rec['status']='wrong_anchor'
                else:
                    self.latest=(rec['index'],rec['epoch'],rec['edit'],image)
                    rec['status']='ready'
            del m,draw,image

    def drain_edits(self):
        if self.edit_job:
            self.edit_job.result()

    def finish(self):
        try:
            self.edit_pool.shutdown(wait=True)
            self.draw_pool.shutdown(wait=True)
            self.drain_edits()
            if self.draw_job:
                self.draw_job.result()
        finally:
            self.closed=True


def last_ready(events, epochs, time_ms):
    """Reconstruct the most recent host publication valid at the query time."""
    epoch = max((number for t,number in epochs if t<=time_ms),default=0)
    return max((r for r in events if r['kind']=='render' and r['status']=='ready'
                and r['epoch']==epoch and r['end']<=time_ms),
               key=lambda r:r['end'],default=None)
