"""View normalization is entirely offline. No query camera or future-based input."""
from pathlib import Path
import json
import numpy as np
from ..b2.policy import Policy as Prior
from ..b2.features import KEEP, features
from .model import predict, select
from .contribution import MODES


SOURCE = {"bonn":"vista", "vista":"bonn", "vista_new":"bonn", "vista_b3":"bonn"}
B3 = tuple("b3_"+mode for mode in MODES) + ("b3_unary",)
BASELINES = ("b1", "tiled_b1", "top36_fill", "route_interaction_fill", "interaction_fill")


class Policy(Prior):
    def __init__(self, variant, model_dir, scene):
        if variant in BASELINES:
            # Use the same cross-scene weights for both unseen VisTa3D sequences.
            super().__init__(variant, Path(model_dir).parents[1]/"b2/models",
                             "vista" if scene == "vista_b3" else scene)
            self.estimator = None
            return
        if variant not in B3:
            raise ValueError("Unknown B3 policy")
        super().__init__("top36_fill", model_dir, scene)
        self.estimator = "risk" if variant == "b3_unary" else variant[3:]
        self.pairs = variant != "b3_unary"
        source = SOURCE[scene]
        path = Path(model_dir)/f"{source}_{self.estimator}.json"
        d = json.loads(path.read_text(encoding="utf8"))
        if d["trained_on"] != source or d["mode"] != self.estimator:
            raise ValueError("Unexpected checkpoint source or objective")
        self.params = {k: np.asarray(v,dtype=np.float32) for k,v in d["weights"].items()}

    def select(self, frame, action, prediction):
        if self.estimator is None:
            return super().select(frame,action,prediction)
        n = len(action["extra"])
        if n <= KEEP:
            return np.arange(n)
        f, edge, attr, _, _ = features(frame,action,prediction)
        m, pair, _, _ = predict(f[None],edge[None],attr[None],self.params,self.estimator=="risk")
        return select(m[0],edge,pair[0] if self.pairs else None,action["peak_pixels"][:n])
