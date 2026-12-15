"""Deterministic reference mapper. Only the mapping partition is read here."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time

import numpy as np
from .sequence import Sequence, digest
from .render import Renderer


@dataclass(frozen=True)
class Config:
    stride: int = 4
    q: float = .5
    steps: int = 2
    base_stride: int = 2
    tile: int = 8
    quota: int = 48
    min_z: float = .12
    max_z: float = 8.
    sigma_px: float = 1.35
    extra_sigma_px: float = .95
    lr: float = .012
    momentum: float = .8
    horizon: int = 2

    def validate(self):
        if (min(self.stride, self.steps, self.base_stride, self.tile) < 1 or self.quota < 0
                or self.horizon < 1 or not 0 < self.min_z < self.max_z or not 0 < self.q < 1
                or not 0 <= self.momentum < 1 or min(self.lr, self.sigma_px, self.extra_sigma_px) <= 0
                or not np.isfinite(list(asdict(self).values())).all()):
            raise ValueError("Invalid mapper configuration")


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class State:
    points: np.ndarray
    velocity: np.ndarray

    @classmethod
    def empty(cls):
        return cls(np.empty((0, 8), np.float32), np.empty((0, 4), np.float64))

    def add(self, block):
        return State(np.concatenate([self.points, block]),
                     np.concatenate([self.velocity, np.zeros((len(block), 4))]))

    @property
    def fingerprint(self):
        return digest(self.points, self.velocity)


def lift(frame, flat, sigma_px, opacity):
    y, x = np.unravel_index(flat, frame.size)
    z = frame.depth[y, x]
    uv1 = np.stack([x, y, np.ones_like(x)], 1)
    local = (uv1 @ np.linalg.inv(frame.K).T) * z[:, None]
    xyz = local @ frame.pose[:3, :3].T + frame.pose[:3, 3]
    sigma = z * sigma_px / np.sqrt(frame.K[0, 0] * frame.K[1, 1])
    return np.column_stack([xyz, sigma, frame.rgb[y, x], np.full(len(z), opacity)]).astype(np.float32)


def propose(state, frame, cfg, render, *, return_prediction=False):
    """Base samples uncovered pixels, optional samples are covered RGB error peaks."""
    pred, _ = render(state.points, frame.K, frame.pose, frame.size)
    y, x = np.indices(frame.size)
    valid = (frame.depth >= cfg.min_z) & (frame.depth <= cfg.max_z)
    hit = np.isfinite(pred[:, :, 4])
    base = np.flatnonzero(valid & ~hit & (y % cfg.base_stride == 0) & (x % cfg.base_stride == 0))
    eligible = np.flatnonzero(valid & hit)
    error = np.mean((pred[:, :, :3] - frame.rgb)**2, axis=2).ravel()
    h, w = frame.size
    tile_ids = (y // cfg.tile * ((w + cfg.tile - 1) // cfg.tile) + x // cfg.tile).ravel()
    ordered = eligible[np.argsort(-error[eligible], kind="stable")]
    # First occurrence is the global highest error for each tile.
    first = np.unique(tile_ids[ordered], return_index=True)[1]
    peaks = ordered[np.sort(first)]
    extra = peaks[:cfg.quota]
    action = dict(base=lift(frame, base, cfg.sigma_px, .78),
                  extra=lift(frame, extra, cfg.extra_sigma_px, .55), base_pixels=base,
                  peak_pixels=peaks, peak_scores=error[peaks])
    return (action, pred) if return_prediction else action


def optimize(state, frame, cfg, render, steps=None):
    """Optimize colors and opacity with momentum. Shape and center remain fixed."""
    points, velocity = state.points.copy(), state.velocity.copy()
    for _ in range(cfg.steps if steps is None else steps):
        _, gradient = render(points, frame.K, frame.pose, frame.size, frame.rgb)
        velocity = cfg.momentum * velocity + gradient
        points[:, 4:] -= cfg.lr * velocity
        np.clip(points[:, 4:7], 0., 1., out=points[:, 4:7])
        np.clip(points[:, 7], .01, .99, out=points[:, 7])
    return State(points, velocity)


def apply_action(state, action, frame, cfg, render, omit=()):
    extra = np.delete(action["extra"], tuple(omit), axis=0) if len(omit) else action["extra"]
    return optimize(state.add(action["base"]).add(extra), frame, cfg, render)


def load_event(root, index):
    with np.load(Path(root) / f"{index:05d}.npz", allow_pickle=False) as archive:
        a = dict(archive)
    return State(a.pop("points"), a.pop("velocity")), a


def action_digest(action):
    return digest(*(action[key] for key in sorted(action)))


def capture(path, outdir, cfg=Config()):
    cfg.validate()
    seq = Sequence(path, cfg.stride)
    mapper = Renderer("cpu", cfg.q)
    frames = seq.mapping()
    out = Path(outdir)
    out.mkdir(exist_ok=False, parents=True)
    state = State.empty()
    records = []
    for i, frame in enumerate(frames):
        start = time.perf_counter()
        action = propose(state, frame, cfg, mapper)
        new = apply_action(state, action, frame, cfg, mapper)
        mapped = time.perf_counter()
        np.savez(out / f"{i:05d}.npz", points=state.points, velocity=state.velocity, **action)
        records.append(dict(index=i, frame_id=frame.uid, timestamp=frame.time,
                            points_before=len(state.points), points_after=len(new.points),
                            n_base=len(action["base"]), n_extra=len(action["extra"]),
                            n_peaks=len(action["peak_pixels"]), before=state.fingerprint,
                            after=new.fingerprint, action=action_digest(action),
                            input_hash=frame.fingerprint, map_ms=(mapped-start)*1e3,
                            archive_ms=(time.perf_counter()-mapped)*1e3))
        state = new
    np.savez(out / "final.npz", points=state.points, velocity=state.velocity)
    manifest = dict(format="splatgain-events-1", name=seq.name, reference_kind=seq.info["reference_kind"],
                    sequence_sha256=seq.sha, config=asdict(cfg), events=records,
                    query_ids=[str(x["id"]) for x in seq.queries])
    save_json(out / "manifest.json", manifest)
    return manifest
