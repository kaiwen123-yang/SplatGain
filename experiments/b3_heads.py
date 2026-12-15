"""Post-hoc 2x2 readout control on the two development clips only."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from experiments.b2_evaluate import evaluate
from splatgain.b3.policy import Policy, SOURCE


# Bits specify whether exposure, direction depend on the candidate. All arms
# retain the frozen backbone and interaction head, including the constant arm.
ARMS = {"both": (True, True), "size": (True, False),
        "direction": (False, True), "neither": (False, False)}


def clamp_heads(params, heads, pos, neg):
    if min(pos, neg) <= 0 or not 0 < pos+neg < 1:
        raise ValueError("Degenerate source means")
    e = pos+neg
    for k, logit in enumerate((np.log(e/(1-e))+9., np.log(pos/neg))):
        if not heads[k]:
            params["unary"][:, k] = 0
            params["unary_b"][k] = logit


def summarize(rows):
    ref = rows["both"]
    def metrics(r):
        a, b = r["end"]["10"]["full"], r["end"]["5"]["full"]
        net = [j["net"]-i["net"] for i,j in zip(ref["frozen"],r["frozen"],strict=True)]
        return dict(net10=a["net_count"], net5=b["net_count"], recovered=a["gain_count"],
                    damaged=a["harm_count"], frozen_delta=sum(net),
                    changed=sum(set(i["kept"])!=set(j["kept"]) for i,j in
                                zip(ref["frozen"],r["frozen"],strict=True)),
                    wins=sum(x>0 for x in net), losses=sum(x<0 for x in net))
    return {k:metrics(r) for k,r in rows.items()}


def run(work, folder):
    def read(p):
        return json.loads((folder/p).read_text(encoding="utf8"))
    calibration = read("calibration.json")["scenes"]
    reference = read("quality.json")
    report = {}
    for scene in ("bonn", "vista"):
        src = SOURCE[scene]
        if calibration[scene]["source"] != src:
            raise ValueError("Invalid training source")
        # Read only the means computed from the training scene. Verify against
        # the corresponding source labels in the opposite direction.
        stats = calibration[scene]["modes"]["risk"]
        means = [stats[k]["source_mean"] for k in ("positive", "negative")]
        for k,v in zip(("positive","negative"), means):
            if v != calibration[src]["modes"]["risk"][k]["truth_mean"]:
                raise ValueError("Mismatched training mean")

        def factory(arm, models, target):
            policy = Policy("b3_risk", models, target)
            clamp_heads(policy.params, ARMS[arm], *means)
            return policy

        rows = evaluate(work/"real", scene, folder/"models", ARMS, factory=factory, view_details=True)
        for key in ("committed", "end", "frozen", "per_view", "final"):
            if rows["both"][key] != reference[scene]["b3_risk"][key]:
                raise ValueError(f"Published reference drift in {scene}: {key}")
        report[scene] = dict(source=src, source_size=sum(means),
                             source_positive_share=means[0]/sum(means),
                             summary=summarize(rows), arms=rows)
        print(scene, report[scene]["summary"], flush=True)
    return dict(scope="post-hoc risk readouts on development scenes, not a timing run",
                heads=ARMS, scenes=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh path")
    result = run(args.work, ROOT/"results/b3")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
