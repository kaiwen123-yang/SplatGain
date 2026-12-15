"""Post-hoc audit of frozen B2 predictions on the original 116 removal sets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b2.network import forward


def check_prediction(root, results=ROOT / "results/b2"):
    recorded = json.loads((results / "finite_pairs.json").read_text(encoding="utf8"))
    report = {}
    for scene, source in (("bonn", "vista"), ("vista", "bonn")):
        model = json.loads((results / "models" / f"{source}_interaction.json").read_text(encoding="utf8"))
        if model["trained_on"] != source or source == scene:
            raise ValueError("Invalid cross-scene model")
        p = {k: np.asarray(v, dtype=np.float32) for k,v in model["weights"].items()}
        rows = {"random_12": [], "cluster_12": []}
        for event in recorded[scene]["records"]:
            i = event["event"]
            with np.load(root / scene / f"{i:03d}.npz", allow_pickle=False) as z:
                if str(z["full_hash"]) != event["full"] or z["edges"].tolist() != event["edges"]:
                    raise ValueError("Unpaired label archive")
                m, interaction = forward(z["f"][None], z["edges"][None], z["attrs"][None],
                                         p, "interaction")
                for key, item in zip(rows, event["subsets"], strict=True):
                    ids = np.asarray(item["drop"])
                    inside = np.isin(z["edges"], ids).all(1)
                    u = -float(m[0, ids].sum())
                    iq = float(interaction[0, inside].sum())
                    ti = item["quadratic"] - item["unary"]
                    rows[key].append(dict(event=i, true=item["true"], oracle_unary=item["unary"],
                                          oracle_pair=item["quadratic"], learned_unary=u,
                                          learned_pair=u+iq, oracle_unary_learned_pair=item["unary"]+iq,
                                          learned_unary_oracle_pair=u+ti))
        report[scene] = {}
        for key, items in rows.items():
            errors = {k: np.abs([r[k]-r["true"] for r in items])
                      for k in items[0] if k not in ("event", "true")}
            diff = errors["learned_pair"]-errors["learned_unary"]
            report[scene][key] = dict(
                n=len(items), mae={k: float(v.mean()) for k,v in errors.items()},
                better=int((diff < -1e-6).sum()), worse=int((diff > 1e-6).sum()),
                tie=int((np.abs(diff) <= 1e-6).sum()))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=ROOT / "work/b2/labels")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with a.output.open("x", encoding="utf8") as f:
        json.dump(check_prediction(a.labels), f, indent=2, allow_nan=False)
        f.write("\n")
