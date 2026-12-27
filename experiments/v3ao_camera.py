"""Compare against held reference after all correction decisions have been sealed."""
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3ao_joint import ROOT, OUT, BEFORE, REFITS, PANEL, TRIALS, read, publish, samples
from experiments.v3al_motion import known_clock, simulated_pose


def check():
    common, poses = known_clock()
    rows = []
    for label in PANEL:
        d = ROOT/label
        T, names = samples(BEFORE/label/"late")
        deltas = np.load(d/"delta.npy", allow_pickle=False)
        records = read(d/"actions.csv")
        assert deltas.shape == (4, 4, 4)
        assert [r["method"] for r in records] == list(REFITS)
        if label in TRIALS:
            actual = np.stack([simulated_pose(1.-i/23.) for i in range(24)])
            origin = "synthetic_"+label.split("_")[1]
        else:
            origin = label.split("_")[0]
            ids = [int(name[:6]) for name in names]
            assert set(ids) <= set(common)
            anchor = poses[origin][common[0]]@np.linalg.inv(poses["known"][common[0]])
            actual = np.stack([anchor@poses["known"][t] for t in ids])
        for q, delta in zip(records, deltas, strict=True):
            rel = np.linalg.inv(actual)@delta@T
            distances = 1.e3*np.linalg.norm(rel[:, :3, 3], axis=1)
            turns = np.degrees(Rotation.from_matrix(rel[:, :3, :3]).magnitude())
            rows.append(dict(source=origin, test=label, method=q["method"], n=len(distances),
                             rmse_mm=float(np.mean(distances**2)**.5), median_mm=float(np.median(distances)),
                             max_mm=float(distances.max()), median_deg=float(np.median(turns))))
    publish(OUT, "cameras", rows)
    for origin in ("synthetic_0", "synthetic_1", "known", "sensor"):
        for k in REFITS:
            z = [r for r in rows if r["method"] == k and r["source"] == origin]
            print(origin, k, len(z), round(np.mean([r["rmse_mm"] for r in z]), 5))


if __name__ == "__main__":
    check()
