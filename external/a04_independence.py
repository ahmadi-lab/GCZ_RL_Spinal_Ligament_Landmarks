"""A04 - Is the ANSYS specimen geometrically distinct from the training vertebrae (S01-S03)?

Each ANSYS vertebra (LPS) is compared with every lumbar training vertebra: centroids are
aligned, rigid ICP (gcz.icp) refines the pose, and the symmetric mean closest-point distance
and the size ratio are recorded.  A copy of a training vertebra would give distances near zero
and size ratio 1.  No reference landmark or prediction is used.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import LEVELS, OUT, out_dir, write_json

import cases  # noqa: E402
import gcz  # noqa: E402
from data_io import SUBJECT_CODE  # noqa: E402

O = out_dir("a04_independence")
COHORT = {"Verse005": LEVELS, "Verse561": LEVELS[:4], "Verse581": LEVELS}


def main():
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    rows = []
    for lv in LEVELS:
        a = np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) @ R.T + t
        a0 = a - a.mean(0)
        for pat, lvs in COHORT.items():
            for tl in lvs:
                b = cases.mesh(pat, tl, "vtk")
                b0 = b - b.mean(0)
                r, tt = gcz.icp(a0, b0, n_sub=5000, max_iter=100, tol=1e-6, seed=7)
                aa = gcz.apply(r, tt, a0)
                d1 = cKDTree(b0).query(aa)[0]
                d2 = cKDTree(aa).query(b0)[0]
                size = float(np.sqrt(((a0 ** 2).sum(1)).mean()) / np.sqrt(((b0 ** 2).sum(1)).mean()))
                rows.append({"ansys_level": lv, "training_vertebra": f"{SUBJECT_CODE[pat]}_{tl}", "same_level": tl == lv,
                             "symmetric_mean_distance_mm": float(0.5 * (d1.mean() + d2.mean())),
                             "hausdorff_mm": float(max(d1.max(), d2.max())), "rms_radius_ratio": size})
    df = pd.DataFrame(rows)
    df.to_csv(O / "shape_distances.csv", index=False)
    best = df.loc[df.groupby("ansys_level").symmetric_mean_distance_mm.idxmin()]
    same = df[df.same_level].groupby("ansys_level").symmetric_mean_distance_mm.agg(["min", "max"])
    res = {"closest_training_vertebra": best[["ansys_level", "training_vertebra", "symmetric_mean_distance_mm", "rms_radius_ratio"]].to_dict("records"),
           "same_level_distance_range_mm": same.round(3).to_dict("index"),
           "overall_min_distance_mm": float(df.symmetric_mean_distance_mm.min()),
           "training_pairs_reference": "for scale: distances between different training subjects at the same level are given in shape_distances_training.csv"}
    # for scale: the same comparison between the three training subjects
    tr = []
    for lv in LEVELS:
        subs = [p for p in COHORT if lv in COHORT[p]]
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                a0 = cases.mesh(subs[i], lv, "vtk"); a0 = a0 - a0.mean(0)
                b0 = cases.mesh(subs[j], lv, "vtk"); b0 = b0 - b0.mean(0)
                r, tt = gcz.icp(a0, b0, n_sub=5000, max_iter=100, tol=1e-6, seed=7)
                aa = gcz.apply(r, tt, a0)
                tr.append({"level": lv, "pair": f"{SUBJECT_CODE[subs[i]]}-{SUBJECT_CODE[subs[j]]}",
                           "symmetric_mean_distance_mm": float(0.5 * (cKDTree(b0).query(aa)[0].mean() + cKDTree(aa).query(b0)[0].mean()))})
    tr = pd.DataFrame(tr)
    tr.to_csv(O / "shape_distances_training.csv", index=False)
    res["training_between_subject_distance_mm"] = {"min": float(tr.symmetric_mean_distance_mm.min()), "max": float(tr.symmetric_mean_distance_mm.max())}
    write_json(O / "independence.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
