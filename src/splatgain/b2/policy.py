"""No query or target inputs: one update given only a map frame and old map."""
import json
from pathlib import Path

import numpy as np
from ..real.mapping import Config, apply_action, propose, lift
from ..real.render import Renderer
from .features import KEEP, features
from .network import choose, forward
from .reallocate import refill, tiled_proposal

OPPOSITE = {"vista": "bonn", "bonn": "vista", "vista_new": "bonn"}
VARIANTS = ("b1", "fast_b1", "top36", "physical", "mlp", "plain", "unary", "interaction")
EXTENSION = ("tiled_b1", "top36_fill", "physical_fill", "unary_fill", "interaction_fill",
             "route_interaction_fill", "route_unary_fill")


class Policy:
    def __init__(self, variant, model_dir, scene):
        if variant not in VARIANTS + EXTENSION:
            raise ValueError("Unknown mapping policy")
        self.tiled = variant in EXTENSION
        self.fill = variant.endswith("_fill")
        self.route = variant.startswith("route_")
        variant = variant.removesuffix("_fill").removeprefix("route_")
        self.variant = variant
        self.cfg = Config()
        self.render = Renderer("cpu" if variant == "b1" else "fast_cpu", self.cfg.q)
        self.mode = "interaction" if variant == "unary" else variant
        self.params = None
        if variant in ("mlp", "plain", "unary", "interaction"):
            source = OPPOSITE[scene]
            params = json.loads((Path(model_dir)/f"{source}_{self.mode}.json").read_text("utf8"))
            if params["trained_on"] != source or params["mode"] != self.mode:
                raise ValueError("Cross-scene training contract violated")
            self.params = {k: np.asarray(v, dtype=np.float32) for k,v in params["weights"].items()}

    def select(self, frame, action, prediction):
        n = len(action["extra"])
        if self.variant in ("b1", "fast_b1", "tiled_b1") or n <= KEEP:
            return np.arange(n)
        if self.variant == "top36":
            return np.arange(KEEP)
        f, edges, attr, _, opportunity = features(frame, action, prediction)
        if self.variant == "physical":
            return np.sort(np.argsort(-opportunity, kind="stable")[:KEEP])
        m, pair = forward(f[None], edges[None], attr[None], self.params, self.mode)
        return choose(m[0], edges, pair[0] if self.variant == "interaction" else None,
                      KEEP, action["peak_pixels"][:n])

    def select_points(self, frame, a, pred):
        n = len(a["extra"])
        self.used_model = False
        if self.fill:
            new = refill(frame, a, pred, self.cfg.quota-min(KEEP, n))
        if self.route and (n < self.cfg.quota or len(new) < self.cfg.quota-KEEP):
            chosen = np.arange(min(KEEP, n))
        else:
            self.used_model = self.params is not None and n > KEEP
            chosen = self.select(frame, a, pred)
        if not self.fill:
            return chosen, (a["extra"] if len(chosen) == len(a["extra"]) else a["extra"][chosen])
        extra = lift(frame, a["peak_pixels"][new], self.cfg.extra_sigma_px, .55)
        return np.r_[chosen, new], np.concatenate([a["extra"][chosen], extra])

    def update(self, state, frame):
        if self.tiled:
            a, pred = tiled_proposal(state, frame, self.cfg, self.render)
        else:
            a, pred = propose(state, frame, self.cfg, self.render, return_prediction=True)
        keep, points = self.select_points(frame, a, pred)
        self.last_ids = keep
        self.last_base = len(a["base"])
        self.last_pool = len(a["extra"])
        a["extra"] = points
        del pred
        return apply_action(state, a, frame, self.cfg, self.render)
