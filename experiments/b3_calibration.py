"""Post-hoc checks of frozen B3 outputs, with no model fitting or rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b3.contribution import MODES, RAW_DENOMINATOR, SCALE, targets
from splatgain.b3.model import predict


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_events(folder, finite):
    data = []
    for row in finite:
        with np.load(folder / f"{row['event']:03d}.npz", allow_pickle=False) as z:
            if (int(z["event"]) != row["event"] or str(z["full_hash"]) != row["full"]
                    or str(z["frame_id"]) != row["frame"] or z["edges"].tolist() != row["edges"]
                    or float(z["threshold"]) != .10):
                raise ValueError("Labels do not match the frozen B2 event and candidate IDs")
            data.append(dict(z))
    return data


def arrays(events, mode):
    labels = [targets(event, mode) for event in events]
    return {**{k: np.stack([e[k] for e in events]) for k in ("f", "edges", "attrs")},
            **{k: np.stack([y[k] for y in labels]) for k in ("m", "pos", "neg", "interaction")}}


def mass_stats(truth, pred, baseline):
    """Both bias and absolute error, avoiding individual zero denominators."""
    total = float(truth.sum())
    return dict(truth_sum=total, predicted_sum=float(pred.sum()),
                truth_mean=float(truth.mean()), predicted_mean=float(pred.mean()),
                source_mean=float(baseline),
                relative_bias=float(pred.sum()/total - 1.) if total else None,
                relative_l1=float(np.abs(pred-truth).sum()/total) if total else None)


def ce(pos, neg, a, b):
    """Mean negative log score in nats with soft targets and stable logits."""
    e = pos + neg
    exposure = e * np.logaddexp(0., -a) + (1-e) * np.logaddexp(0., a)
    direction = pos * np.logaddexp(0., -b) + neg * np.logaddexp(0., b)
    return dict(exposure=float(exposure.mean()), direction=float(direction.mean()),
                total=float((exposure+direction).mean()))


def calibration(train, test, a, b):
    pos, neg = test["pos"], test["neg"]
    if not (a.shape == b.shape == pos.shape == neg.shape and np.isfinite(a).all()
            and np.isfinite(b).all() and np.all(pos >= 0) and np.all(neg >= 0)
            and np.all(pos + neg <= 1)):
        raise ValueError("Invalid predictions or mass")
    # Constant prediction uses the other scene only, without the evaluation labels.
    sp, sn = float(train["pos"].mean()), float(train["neg"].mean())
    if min(sp, sn) <= 0 or sp+sn >= 1:
        raise ValueError("Constant prediction is on the simplex boundary")
    a, b = a.astype(float), b.astype(float)
    e = np.exp(-np.logaddexp(0., -a))
    positive = e * np.exp(-np.logaddexp(0., -b))
    negative = e * np.exp(-np.logaddexp(0., b))
    observed = ce(pos, neg, a, b)
    constant = ce(pos, neg, np.log((sp+sn)/(1-sp-sn)), np.log(sp/sn))
    difference = {k: observed[k]-constant[k] for k in observed}
    return dict(exposure=mass_stats(pos+neg, e, sp+sn), positive=mass_stats(pos, positive, sp),
                negative=mass_stats(neg, negative, sn), model_ce=observed,
                source_constant_ce=constant, difference_ce=difference,
                relative_ce=difference["total"]/constant["total"])


def ray_factor(mode, event):
    """The remaining B3 modes need per-view outcomes for the omitted subset."""
    if mode == "raw":
        return RAW_DENOMINATOR/SCALE
    if mode == "pooled":
        if len(set(event["query_ids"])) != len(event["nref"]):
            raise ValueError("Use only unique queries for a pooled count conversion")
        return float(event["nref"].sum())/SCALE
    raise ValueError("Cannot invert a view-weighted or cost-weighted target into raw counts")


def subset_errors(events, records, mode, test, m, pair, b2):
    rows = dict(random_12=[], cluster_12=[])
    for i, (event, reference) in enumerate(zip(events, records, strict=True)):
        factor = ray_factor(mode, event)
        edges = event["edges"]
        for label, item in zip(rows, reference["subsets"], strict=True):
            ids = np.asarray(item["drop"])
            inside = np.isin(edges, ids).all(1)
            pred_m = -m[i, ids].astype(float).sum() * factor
            pred_i = pair[i, inside].astype(float).sum() * factor
            oracle_m = -test["m"][i, ids].sum() * factor
            oracle_i = test["interaction"][i, inside].sum() * factor
            np.testing.assert_allclose([oracle_m, oracle_m+oracle_i],
                                       [item["unary"], item["quadratic"]], atol=1e-8, rtol=0)
            rows[label].append(dict(true=item["true"], learned_unary=pred_m,
                                    learned_pair=pred_m+pred_i,
                                    oracle_unary_learned_pair=oracle_m+pred_i,
                                    learned_unary_oracle_pair=pred_m+oracle_i))
    out = {}
    for name, cases in rows.items():
        error = {k: float(np.mean([abs(c[k]-c["true"]) for c in cases]))
                 for k in cases[0] if k != "true"}
        base = b2[name]
        if base["n"] != len(cases):
            raise ValueError("Subset support changed")
        out[name] = dict(n=len(cases), mae=error, b2_mae=base["mae"],
                         mae_delta_vs_b2={k: v-base["mae"][k] for k, v in error.items()})
    return out


def build(root, results=ROOT/"results"):
    models = results/"b3/models"
    audit = read(models/"audit.json")
    finite = read(results/"b2/finite_pairs.json")
    b2 = read(results/"b2/prediction_check.json")
    scenes = {s: load_events(root/s, finite[s]["records"]) for s in ("bonn", "vista")}
    report = {}
    for target, source in [("bonn", "vista"), ("vista", "bonn")]:
        events = scenes[target]
        detail = {}
        for mode in MODES:
            key = f"{source}_{mode}"
            model = read(models/f"{key}.json")
            train, test = arrays(scenes[source], mode), arrays(events, mode)
            digest = hashlib.sha256(b"".join(v.tobytes() for v in train.values())).hexdigest()
            if (source != model["trained_on"] or mode != model["mode"]
                    or target != audit[key]["eval_on"] or digest != model["sha256"]):
                raise ValueError("Frozen fit and evaluation split mismatch")
            weights = {k: np.asarray(v, dtype="f") for k, v in model["weights"].items()}
            m, pair, a, b = predict(test["f"], test["edges"], test["attrs"], weights, mode=="risk")
            np.testing.assert_allclose(np.abs(m-test["m"]).mean(), audit[key]["matched_mae"],
                                       rtol=1e-5, atol=1e-6)
            row = calibration(train, test, a, b)
            if mode in ("raw", "pooled"):
                row["count_check"] = subset_errors(events, finite[target]["records"], mode,
                                                    test, m, pair, b2[target])
            detail[mode] = row
        report[target] = dict(source=source, candidates=len(events)*48, modes=detail)
    return dict(scope="Frozen cross-scene models. No fitting. Average per candidate, 10 cm.",
                units="Unscaled probability masses and natural-log CE. Changes in correct ray "
                      "counts available for raw and pooled only. Relative errors are fractions.",
                signs="CE and count MAE differences are model minus reference. Lower is better.",
                scenes=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/b3/labels"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
    for scene, result in report["scenes"].items():
        for mode, row in result["modes"].items():
            print(scene, mode, row["exposure"]["relative_bias"], row["relative_ce"])
