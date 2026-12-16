"""The derivative through clipped axes is distinct from the centre derivative."""
from pathlib import Path
import sys
import unittest
import shutil
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from splatgain.v3b_map_projection import BoundedTiled, bounded_pullback, project_bounded, ray
from experiments.v3_map_projection import bounded_field
from splatgain.tiled import project


def sample():
    k = np.array([[27., 0., 15.], [0., 21., 11.], [0., 0., 1.]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([.1, -.25, .2]).as_matrix()
    pose[:3, 3] = [.4, -.2, .6]
    xyz = np.array([[0., .1, 1.], [1.1, -.04, 1.1], [-.6, -1.4, 1.2], [2., 1.5, 1.5],
                    [1., .5, .04]])
    vals = dict(center=xyz @ pose[:3, :3].T+pose[:3, 3], ids=np.arange(len(xyz)),
                orientation=Rotation.from_rotvec(np.arange(15).reshape(5, 3)/12.).as_matrix(),
                log_scale=np.log(np.tile([.37, .21, .10], (5, 1))),
                opacity_logit=np.linspace(1., 2., 5), rgb=np.arange(15).reshape(5, 3)/15.)
    return vals, k, pose, (24, 32)


def offset(data, pose, changes, eps):
    modified = {k: v.copy() for k, v in data.items()}
    for name in ("center", "log_scale", "opacity_logit", "rgb"):
        modified[name] += eps*changes[name]
    modified["orientation"] = Rotation.from_rotvec(eps*changes["rotation"]).as_matrix() @ data["orientation"]
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_rotvec(eps*changes["pose"][3:]).as_matrix()
    delta[:3, 3] = eps*changes["pose"][:3]
    return modified, pose @ np.linalg.inv(delta)


class Bounded(unittest.TestCase):
    def test_interior_and_both_saturation_axes(self):
        f, k, pose, size = sample()
        s, ids, ctx = project_bounded(f, k, pose, size)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(ctx[4].tolist(), [[True, True], [False, True], [True, False], [False, False]])
        old = project(bounded_field(f, k, pose, size), k, pose)[0]
        np.testing.assert_allclose(s, old, rtol=1.e-12, atol=1.e-12)
        upstream = np.random.default_rng(61).standard_normal(s.shape)
        grad = upstream.copy()
        # Native screen kernels return a logit derivative after the sigmoid.
        grad[:, 6] *= s[:, 6]*(1.-s[:, 6])
        pull = bounded_pullback(ctx, grad)
        for name, value in pull.items():
            for idx in np.ndindex(value.shape):
                changes = {key: np.zeros_like(x) for key, x in pull.items()}
                changes[name][idx] = 1
                def scalar(eps):
                    d, T = offset(f, pose, changes, eps)
                    return (project_bounded(d, k, T, size)[0]*upstream).sum()
                self.assertAlmostEqual((scalar(1.e-6)-scalar(-1.e-6))/2.e-6, value[idx],
                                       delta=3.e-6, msg=f"{name} {idx}")

    @unittest.skipUnless(shutil.which("g++"), "native C++ toolchain required")
    def test_rendered_directional_gradients(self):
        f, k, pose, size = sample()
        engine = BoundedTiled("cpu", build_dir="work/map/build")
        rng = np.random.default_rng(277)
        upstream = rng.normal(size=(*size, 5))
        img, grad, _ = engine(f, k, pose, size, upstream)
        self.assertTrue(np.isfinite(img).all())
        def value(changes, eps):
            field, T = offset(f, pose, changes, eps)
            out = engine(field, k, T, size)[0]
            return float((out[..., :5]*upstream).sum())
        for name in grad:
            direction = {key: np.zeros_like(x) for key, x in grad.items()}
            direction[name] = rng.normal(size=grad[name].shape)
            finite = (value(direction, 1.e-6)-value(direction, -1.e-6))/2.e-6
            self.assertAlmostEqual(finite, float((direction[name]*grad[name]).sum()), delta=2.e-6)

    def test_transmission_and_ties(self):
        screen = np.array([[1., 0., .1, 1., 0., 1., .5, 1., 0., 0.],
                           [1., 0., .1, 1., 0., 1., .75, 0., 1., 0.],
                           [1., 0., .5, 1., 0., 1., .8, 0., 0., 1.]])
        rows = ray(screen, np.array([2, 1, 0]), (1, 0), .3)
        self.assertEqual(rows["id"].tolist(), [1, 2])
        np.testing.assert_allclose(rows["before"], [1., .25])
        np.testing.assert_allclose(rows["after"], [.25, .125])
        self.assertEqual(rows["weight"].sum()+rows["after"][-1], 1.)


if __name__ == "__main__":
    unittest.main()
