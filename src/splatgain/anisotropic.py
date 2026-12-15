"""Small, dense, differentiable reference for the S1 pinhole model.

World and camera positions use metres. Pixel centres have integer coordinates.
Depth sorting and near clipping are discrete. The smooth output comprises
RGB, unnormalised depth moment and opacity, not threshold surface depth.
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = .05
    blur_var: float = .09

    def __post_init__(self):
        params = (self.fx, self.fy, self.cx, self.cy, self.near, self.blur_var)
        if not all(map(math.isfinite, params)) or min(
            self.width, self.height, self.fx, self.fy, self.near, self.blur_var
        ) <= 0:
            raise ValueError("invalid camera or blur variance")


@dataclass(frozen=True)
class Rigid:
    """Source-to-target transform acting on a column as R @ point + t."""
    rotation: Tensor
    translation: Tensor

    def compose(self, before):
        return Rigid(self.rotation @ before.rotation,
                     self.rotation @ before.translation + self.translation)

    def apply(self, points):
        return points @ self.rotation.T + self.translation


def rotation_vector(omega):
    """SO(3) exponential with a finite derivative at the origin."""
    x, y, z = omega.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    return torch.linalg.matrix_exp(skew.reshape(*omega.shape[:-1], 3, 3))


def rigid(delta):
    """Local chart [t_x, t_y, t_z, omega_x, omega_y, omega_z] in metres/rad."""
    if delta.shape != (6,):
        raise ValueError("expected one shared six-dimensional pose")
    return Rigid(rotation_vector(delta[3:]), delta[:3])


@dataclass(frozen=True)
class Gaussians:
    ids: Tensor                # N distinct integer identities, preserved on permutation
    center: Tensor             # N x 3
    orientation: Tensor        # N x 3 x 3, columns are principal axes
    log_scale: Tensor          # N x 3, log standard deviations
    opacity_logit: Tensor      # N
    rgb: Tensor                # N x 3, view independent

    def __post_init__(self):
        n = len(self.ids)
        if self.ids.shape != (n,) or self.ids.dtype != torch.long or len(self.ids.unique()) != n:
            raise ValueError("expected unique int64 Gaussian ids")
        if (self.center.shape != (n, 3) or self.log_scale.shape != (n, 3)
                or self.rgb.shape != (n, 3) or self.orientation.shape != (n, 3, 3)
                or self.opacity_logit.shape != (n,)):
            raise ValueError("invalid Gaussian tensor dimensions")


@dataclass(frozen=True)
class Image:
    rgb: Tensor
    depth_moment: Tensor
    opacity: Tensor
    surface_depth: Tensor      # first cumulative opacity >= 0.5, 0 if no hit
    sorted_ids: Tensor         # all centres passing the near plane


def render(field: Gaussians, world_to_camera: Rigid, camera: Pinhole,
           background=(.05, .05, .05)) -> Image:
    """Full projected ellipses and front-to-back compositing, O(H*W*N).

    No footprint cutoff or per-tile acceleration. An offscreen centre can
    therefore still contribute. Depth moment has a zero background.
    """
    centers = world_to_camera.apply(field.center)
    # Cull before division. Stable depth sort breaks ties by physical id.
    order = torch.argsort(field.ids)
    order = order[centers[order, 2] > camera.near]
    order = order[torch.argsort(centers[order, 2], stable=True)]
    x, y, z = centers[order].unbind(-1)
    fxz, fyz = camera.fx / z, camera.fy / z
    uv = torch.stack((fxz*x + camera.cx, fyz*y + camera.cy), -1)
    zero = torch.zeros_like(z)
    projection = torch.stack((fxz, zero, -fxz*x/z, zero, fyz, -fyz*y/z), -1).reshape(-1, 2, 3)
    axes = (world_to_camera.rotation @ field.orientation[order]) * field.log_scale[order].exp()[:, None]
    projected = projection @ axes
    eye = torch.eye(2, dtype=z.dtype, device=z.device)
    covariance = projected @ projected.transpose(1, 2) + camera.blur_var * eye
    precision = torch.linalg.inv(covariance)

    rows = torch.arange(camera.height, dtype=z.dtype, device=z.device)
    cols = torch.arange(camera.width, dtype=z.dtype, device=z.device)
    py, px = torch.meshgrid(rows, cols, indexing="ij")
    offset = torch.stack((px, py), -1).reshape(1, -1, 2) - uv[:, None]
    exponent = -.5 * ((offset @ precision) * offset).sum(-1)
    alpha = field.opacity_logit[order, None].sigmoid() * exponent.exp()
    through = torch.cat((alpha.new_ones(1, px.numel()), 1-alpha), 0).cumprod(0)
    weights = through[:-1] * alpha
    rgb = weights.T @ field.rgb[order] + through[-1, :, None] * z.new_tensor(background)
    # The threshold channel is for evaluation only. Append an explicit no-hit bin.
    with torch.no_grad():
        hit = (through[1:] > .5).long().sum(0)
        surface = torch.cat((z, z.new_zeros(1)))[hit]
    return Image(rgb.reshape(*px.shape, 3), (weights.T @ z).reshape_as(px),
                 (1-through[-1]).reshape_as(px), surface.reshape_as(px), field.ids[order])
