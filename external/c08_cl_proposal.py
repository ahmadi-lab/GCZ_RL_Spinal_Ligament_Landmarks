"""C08 - Proposed positions of the CL candidates for independent review (NOT used in any evaluation).

The label audit (c03) found that the CL candidates lie 6.8-13.6 mm from the vertebra with which their facet joint is
formed, whereas the expert CL annotations of the Expert-Annotated Dataset lie at 1.2 mm (median; 95th percentile 3.1 mm).
For each CL candidate this script proposes the nearest vertex of its own vertebra, on the same side of the mid-sagittal
plane, whose distance to the articulating vertebra (cranial for the superior part, caudal for the inferior part) is at most
3.1 mm, the 95th percentile of the expert CL points. No prediction is used. Candidates whose articulating vertebra is not part
of the model receive no proposal. Output: outputs/c08_cl_proposal/cl_proposals_for_review.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import LEVELS, OUT, out_dir

O = out_dir("c08_cl_proposal")
ORDER = ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]
LIMIT = float(np.nanquantile(pd.read_csv(OUT / "c03_label_audit" / "expert_points_training.csv").query("ligament == 'CL' and part in ['S', 'I']")
                          .pipe(lambda e: np.where(e.part == "S", e.d_cranial_neighbor_mm, e.d_caudal_neighbor_mm)), 0.95))


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    V = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) for lv in LEVELS}
    T = {lv: cKDTree(v) for lv, v in V.items()}
    rows = []
    for c in ref[ref.Ligament == "CL"].itertuples():
        i = ORDER.index(c.Vertebra)
        nb = ORDER[i - 1] if c.Part == "S" else ORDER[i + 1]
        p = np.array([c.X_mm, c.Y_mm, c.Z_mm])
        row = {"CandidateID": c.CandidateID, "vertebra": c.Vertebra, "part": c.Part, "side": c.Side, "x": p[0], "y": p[1], "z": p[2],
               "articulating_vertebra": nb, "distance_to_articulating_mm": float(T[nb].query(p)[0]) if nb in T else np.nan}
        if nb in T:
            v = V[c.Vertebra]
            mid = v[:, 0].mean()
            d_nb = T[nb].query(v)[0]
            ok = (d_nb <= LIMIT) & ((v[:, 0] > mid) == (p[0] > mid))
            if ok.any():
                cand = v[ok]
                j = int(np.argmin(np.linalg.norm(cand - p, axis=1)))
                q = cand[j]
                row.update({"proposed_x": q[0], "proposed_y": q[1], "proposed_z": q[2], "proposed_distance_to_articulating_mm": float(T[nb].query(q)[0]),
                            "displacement_mm": float(np.linalg.norm(q - p))})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(O / "cl_proposals_for_review.csv", index=False)
    print(f"limit {LIMIT:.2f} mm;", df[["CandidateID", "distance_to_articulating_mm", "displacement_mm"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
