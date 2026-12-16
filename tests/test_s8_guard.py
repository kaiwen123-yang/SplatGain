from dataclasses import replace
from pathlib import Path
import shutil
import sys
import unittest

import numpy as np

from experiments.s8_guard_summary import ROOMS, ARMS, EXTRA, read, summary, verify_objects
from experiments.s8_guard_objects import support
from splatgain.layer_guard import (RULES, DERIVATIVES, DIAGNOSTICS, RADIUS, evidence,
                                   layers, color_derivative, vetoes, tile_vetoes)
from splatgain.real.sequence import Frame
from splatgain.tiled import Tiled

ROOT = Path(__file__).resolve().parents[1]


def sample():
    field = dict(ids=np.arange(2, dtype=np.int64), center=np.array([[0., 0., 1.], [.04, .01, 1.4]]),
                 orientation=np.repeat(np.eye(3)[None], 2, axis=0),
                 log_scale=np.log([[.08, .05, .01], [.06, .04, .01]]),
                 rgb=np.array([[.9, .1, .1], [.2, .9, .3]]), opacity_logit=np.ones(2))
    K = np.array([[34., 0., 15.], [0., 34., 15.], [0., 0., 1.]])
    frame = Frame("rgbd", 0., K, np.eye(4), np.ones((31, 31, 3)) * .3, np.ones((31, 31)))
    return field, frame


class LayerGuard(unittest.TestCase):
    def test_layer_cases_and_missing_color(self):
        z = np.array([[1.]])
        d = np.array([[.6, 1.04, 1.3, 0., 1.3]])
        inside = np.array([[True, True, True, True, False]])
        x = layers(d, z, np.full_like(d, .125), inside)
        for i, name in enumerate(("near", "same", "far", "missing")):
            np.testing.assert_array_equal(np.flatnonzero(x[name]), [i])
        np.testing.assert_allclose(x["joint"], [[0., .5, 1., .5, 0.]])
        np.testing.assert_allclose(x["valid"], [[0., .5, 1., 0., 0.]])
        np.testing.assert_allclose(x["color_valid"], [[0., .5, .5, 0., 0.]])

    def test_prefix_time_identity_and_view_masks(self):
        field, f = sample()
        window = [replace(f, time=t) for t in (1., 2., 3.)]
        scores = evidence(field, field["ids"], window, 3.)
        self.assertGreater(scores["same"][0], 0)
        self.assertGreater(scores["near"][1], 0)
        np.testing.assert_array_equal(scores["history"], [0., 0.])
        for ids, frames, clock in ((np.array([1, 1]), window, 3.),
                                  (field["ids"], window, 2.),
                                  (field["ids"], window[::-1], 3.),
                                  (field["ids"], [replace(window[0], mask=f.depth > 0), *window[1:]], 3.)):
            with self.assertRaises(ValueError):
                evidence(field, ids, frames, clock)

    def test_ring_radius_and_occluded_or_outside_samples(self):
        def diff(x):
            return np.exp(-.5 * (x / 1.25)**2) - np.exp(-.5 * x**2)
        self.assertGreater(diff(RADIUS), diff(RADIUS + .01))
        self.assertGreater(diff(RADIUS), diff(RADIUS - .01))
        field, f = sample()
        field["center"][:, 2] = -1
        window = [replace(f, time=t) for t in (1., 2., 3.)]
        for ids in (field["ids"], np.array([], dtype=int)):
            scores = evidence(field, ids, window, 3.)
            self.assertTrue(all(not v.any() for v in scores.values()))

    def test_exact_budget_and_shared_tie_break(self):
        code = np.array([1, 6, 6, 0, 4, 6, 6, 6, 3])
        scores = {k: np.zeros(5) for k in (*RULES, *DERIVATIVES, *DIAGNOSTICS)}
        initial = vetoes(code, scores, 29, 4)
        for group in (RULES, DERIVATIVES, DIAGNOSTICS):
            for blocked in vetoes(code, scores, 29, 4, group=group).values():
                np.testing.assert_array_equal(blocked, initial["random"])
                np.testing.assert_array_equal(code[blocked], [6, 6])
        scores["joint"][:2] = 1.
        np.testing.assert_array_equal(vetoes(code, scores, 29, 4)["joint"], [1, 2])
        scores["grad_all"] = np.array([-1., -4., -3., -2., -6.])
        np.testing.assert_array_equal(vetoes(code, scores, 29, 4, group=DERIVATIVES)["grad_all"], [1, 6])
        scores["joint"][0] = np.nan
        with self.assertRaises(ValueError):
            vetoes(code, scores, 29, 4)

    def test_matched_tile_quotas(self):
        group = np.repeat(np.arange(4), [1, 2, 4, 6])
        code = np.full(len(group), 6, dtype=int)
        score = np.arange(len(group))
        blocked = tile_vetoes(code, group, {"joint": score, "valid": -score}, 11, 2)
        a = np.bincount(group[blocked["tile_random"]], minlength=4)
        self.assertEqual(a.sum(), 4)
        for ids in blocked.values():
            np.testing.assert_array_equal(np.bincount(group[ids], minlength=4), a)
        self.assertNotEqual(blocked["tile_joint"].tolist(), blocked["tile_valid"].tolist())
        with self.assertRaises(ValueError):
            tile_vetoes(code, np.full_like(code, -1), {}, 11, 2)

    def test_object_projection_requires_surface_and_field_of_view(self):
        _, f = sample()
        obj = np.zeros_like(f.depth, bool)
        obj[15, 15] = True
        points = np.array([[0, 0, 1], [0, 0, 2], [.1, 0, 1], [0, 4, 1], [0, 0, -.5]])
        hit, bg = support(points, replace(f, mask=obj), f.pose)
        np.testing.assert_array_equal(np.flatnonzero(hit), [0])
        np.testing.assert_array_equal(np.flatnonzero(bg), [2])

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"), "requires Linux CPU raster")
    def test_two_tangent_color_sse_direction(self):
        field, f = sample()
        backend = Tiled("cpu", build_dir=ROOT / "work/s8/guard/native")
        derivative = color_derivative(field, f, backend)
        def loss(i, step):
            ls = field["log_scale"].copy()
            ls[i, :2] += step * np.log(1.25)
            rgb = backend(dict(field, log_scale=ls), f.K, f.pose, f.size)[0][..., :3]
            return np.square(rgb - f.rgb).sum()
        for i in range(2):
            est = (loss(i, 1.e-5) - loss(i, -1.e-5)) / 2.e-5
            self.assertAlmostEqual(derivative[i], est, places=6)

    def test_frozen_summaries(self):
        folder = ROOT / "results/s8"
        def joined(suffix):
            return read(folder / f"guard_{suffix}.csv") + read(folder / f"guard_extra_{suffix}.csv")
        actions, views = joined("actions"), joined("views")
        records = [r for n in ROOMS for r in summary(actions, views, n)]
        self.assertEqual(len(records), 4 * 3 * 2 * (len(ARMS) + len(EXTRA)))
        for tag, arms in (("", ARMS), ("extra_", EXTRA)):
            archived = read(folder / f"guard_{tag}summary.csv")
            self.assertEqual(archived, [{k: str(v) for k, v in r.items()} for r in records
                                        if r["method"] in arms])
        verify_objects(read(folder / "guard_candidates.csv"), actions)
