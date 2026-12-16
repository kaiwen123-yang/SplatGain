"""Small CPU RGB-D seed map. Frame.pose is camera-to-world, in metres."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .anisotropic import Gaussians, Pinhole, Rigid, render
from .real.sequence import Frame, digest


MAX_ADDITIONS = 48
ASSOCIATION = .05
FORMAT = "seedmap-v1"
QUOTA_FORMAT = "seedmap-v2-quota"


def _empty():
    center = torch.empty(0, 3, dtype=torch.float32)
    return Gaussians(torch.empty(0, dtype=torch.long), center, center.new_empty(0, 3, 3),
                     center.clone(), center.new_empty(0), center.clone())


def _camera(frame):
    k = frame.K
    pose = frame.pose
    if (k.shape != (3, 3) or k[0, 1] != 0. or k[1, 0] != 0.
            or not np.allclose(k[2], [0., 0., 1.])):
        raise ValueError("expected a rectified pinhole camera")
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError("expected a rigid camera-to-world pose")
    h, w = frame.size
    return Pinhole(w, h, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))


def _matches(field, frame, valid):
    """At most one old centre per valid observed pixel. No rendering or truth lookup."""
    h, w = valid.shape
    cam = (field.center.numpy()-frame.pose[:3, 3]) @ frame.pose[:3, :3]
    points = np.flatnonzero(cam[:, 2] > .05)
    uvz = cam[points] @ frame.K.T
    x, y = np.rint(uvz[:, :2]/uvz[:, 2:]).astype(np.int64).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    points, x, y = points[inside], x[inside], y[inside]
    error = np.abs(cam[points, 2]-frame.depth[y, x])
    good = valid[y, x] & (error <= ASSOCIATION)
    pixels = (y*w+x)[good]
    points = points[good]
    order = np.lexsort((field.ids.numpy()[points], error[good], pixels))
    unique = order[np.diff(pixels[order], prepend=-1) != 0]
    return points[unique], pixels[unique]


def _axes(local, valid, pixels, rotation):
    """Use centred measured tangents, falling back to image-parallel axes at edges."""
    y, x = np.unravel_index(pixels, valid.shape)
    h, w = valid.shape
    good = (x > 0) & (x+1 < w) & (y > 0) & (y+1 < h)
    dirs = np.broadcast_to(np.eye(3), (len(y), 3, 3)).copy()
    i = np.flatnonzero(good)
    yy, xx = y[i, None]+[0, 0, -1, 1], x[i, None]+[-1, 1, 0, 0]
    around = local[yy, xx]
    z = local[y[i], x[i], 2]
    support = valid[yy, xx].all(1) & (np.abs(around[..., 2]-z[:, None]).max(1) <= np.maximum(.05, .08*z))
    a = around[:, 1]-around[:, 0]
    normal = np.cross(a, around[:, 3]-around[:, 2])
    support &= np.linalg.norm(normal, axis=1) > 1.e-10
    a, normal = a[support], normal[support]
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    dirs[i[support]] = np.stack((a, np.cross(normal, a), normal), -1)
    return rotation @ dirs, int(support.sum())


class SeedMap:
    """Projective running means plus RGB-D births. No hidden optimizer or query input."""
    def __init__(self, *, max_additions=MAX_ADDITIONS):
        if type(max_additions) is not int or not 0 < max_additions <= np.iinfo(np.int32).max:
            raise ValueError("expected a positive integer addition budget")
        self.max_additions = max_additions
        self.field = _empty()
        self.counts = np.empty(0, dtype=np.int64)
        self.last_time = -np.inf
        self.frames = 0

    def update(self, frame: Frame, *, association=None):
        """Accumulate a single, strictly later map frame. No supplied reference depth."""
        camera = _camera(frame)
        if not np.isfinite(frame.time) or not frame.time > self.last_time:
            raise ValueError("expected increasing timestamps")
        z = frame.depth
        if frame.rgb.shape != z.shape + (3,) or not np.isfinite(frame.rgb).all():
            raise ValueError("invalid registered RGB")
        valid = np.isfinite(z) & (z >= .12) & (z <= 8.)
        y, x = np.indices(z.shape)
        rays = np.stack(((x-camera.cx)/camera.fx, (y-camera.cy)/camera.fy, np.ones_like(x)), -1)
        local = rays * np.where(valid, z, 0.)[..., None]
        world = local.reshape(-1, 3) @ frame.pose[:3, :3].T + frame.pose[:3, 3]
        rgb = frame.rgb.reshape(-1, 3)
        old, pixels = _matches(self.field, frame, valid)
        missing = valid.ravel().copy()
        missing[pixels] = False
        candidates = np.flatnonzero(missing)
        add = candidates
        if len(self.counts) and len(add) > self.max_additions:
            # Midpoint of each equal-width interval in the raster-ordered candidate list.
            add = add[((np.arange(self.max_additions)+.5)*len(add)/self.max_additions).astype(int)]
        axes, normals = _axes(local, valid, add, frame.pose[:3, :3])
        width = .62*z.ravel()[add] / np.sqrt(camera.fx*camera.fy)
        scale = width[:, None] * [1., 1., .18]
        n = len(self.counts)
        new = dict(ids=np.arange(n, n+len(add), dtype=np.int64), center=world[add],
                   orientation=axes, log_scale=np.log(scale), opacity_logit=np.full(len(add), np.log(4.)),
                   rgb=rgb[add])
        arrays = {k:torch.cat((v, torch.as_tensor(new[k], dtype=v.dtype)))
                  for k, v in vars(self.field).items()}
        weights = 1./(self.counts[old, None]+1)
        for key, measured in (("center", world), ("rgb", rgb)):
            values = arrays[key].numpy()
            values[old] += weights*(measured[pixels]-values[old])
        self.field = Gaussians(**arrays)
        self.counts = np.concatenate((self.counts, np.ones(len(add), dtype=np.int64)))
        self.counts[old] += 1
        self.last_time = float(frame.time)
        self.frames += 1
        if association is not None:
            # Pass the actual matched rows and sampled birth pixels once; callers
            # can maintain stable identities without repeating projective matching.
            association(old, pixels, add)
        return dict(uid=frame.uid, valid=int(valid.sum()), matched=len(old), candidates=len(candidates),
                    added=len(add), measured_normals=normals, points=len(self.counts))

    @torch.no_grad()
    def render(self, frame: Frame, *, isotropic=False, equal_volume=False):
        """Only image dimensions, intrinsics and T_wc enter the query renderer."""
        camera = _camera(frame)
        rotation = self.field.center.new_tensor(frame.pose[:3, :3].T)
        pose = Rigid(rotation, -(rotation @ self.field.center.new_tensor(frame.pose[:3, 3])))
        field = self.field
        if equal_volume and not isotropic:
            raise ValueError("equal_volume is an isotropic control")
        if isotropic:
            scale = field.log_scale.mean(1, keepdim=True) if equal_volume else field.log_scale[:, :1]
            field = replace(field, log_scale=scale.expand(-1, 3))
        return render(field, pose, camera)

    def _state(self):
        state = dict(version=np.array(FORMAT), time=np.array(self.last_time), frames=np.array(self.frames),
                     counts=self.counts, **{k:v.numpy() for k, v in vars(self.field).items()})
        # Keep the v1 bytes and fingerprints unchanged at the historical default.
        if self.max_additions != MAX_ADDITIONS:
            state.update(version=np.array(QUOTA_FORMAT), max_additions=np.array(self.max_additions,np.int64))
        return state

    @property
    def fingerprint(self):
        return digest(*self._state().values())

    def save(self, path):
        """Numeric, pickle-free snapshot including every field needed for continuation."""
        with Path(path).open("xb") as stream:
            np.savez(stream, **self._state())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            version = data["version"].item()
            if version == FORMAT:
                mapper = cls()
            elif version == QUOTA_FORMAT:
                mapper = cls(max_additions=data["max_additions"].item())
            else:
                raise ValueError("unknown map snapshot")
            mapper.last_time = float(data["time"].item())
            mapper.frames = int(data["frames"].item())
            mapper.counts = data["counts"]
            mapper.field = Gaussians(**{k:torch.from_numpy(data[k]) for k in vars(mapper.field)})
        if (mapper.counts.shape != (len(mapper.field.ids),) or mapper.counts.dtype != np.int64
                or np.any(mapper.counts < 1) or np.any(mapper.counts > mapper.frames)
                or not np.array_equal(mapper.field.ids.numpy(), np.arange(len(mapper.counts)))):
            raise ValueError("invalid observation counts or ids")
        return mapper
