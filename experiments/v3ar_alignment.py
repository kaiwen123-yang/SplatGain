"""Post-seal SE(3)-aligned ATE and adjacent common-pair RPE, never used for rendering."""
import numpy as np
from experiments.v3ar_rebuild import ARMS, END, OUT, gauge, panel, publish, read
from splatgain.v3.trajectory import evaluate


def main():
    panel()
    first = {(x["cut"], x["arm"]):x for f in ("poses", "dense_poses") for x in read(OUT/(f+".csv"))}
    rows = []
    for key in END:
        clock, ref = gauge(key,"known")
        for arm in ARMS[1:]:
            indices, T = gauge(key,arm)
            assert indices == clock
            anchor = np.sqrt(np.mean(np.square(T[:,:3,3]-ref[:,:3,3]).sum(1)))
            assert abs(100*anchor-float(first[str(key),arm]["anchor_cm"]))<1.e-7
            metrics = evaluate(T,ref)
            assert metrics["ate_rmse_m"] <= anchor+1.e-10
            rows.append(dict(cut=key, arm=arm, matched=len(clock), anchor_cm=100*anchor,
                             ate_cm=100*metrics["ate_rmse_m"],
                             step_cm=100*metrics["rpe_translation_rmse_m"],
                             step_deg=np.degrees(metrics["rpe_rotation_rmse_rad"])))
    publish(OUT,"alignment",rows)
    print("checked", len(rows), "paired sets", flush=True)


if __name__ == "__main__":
    assert __debug__
    main()
