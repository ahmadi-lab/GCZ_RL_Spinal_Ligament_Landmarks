"""A08 - POST HOC (added after the primary scoring): why the external distances are large.

Not part of the prespecified protocol; reported separately and labelled post hoc.  It changes no
primary result.  Three descriptive analyses:
  1. Axis decomposition of the vector from each reference location to its nearest same-class
     prediction (left-right, anterior-posterior, superior-inferior components).
  2. Annotation convention: normalized height z_n, lateral offset u and number of points per
     vertebra of the expert annotations of the 14 training vertebrae (SpineToolkit) versus the
     ANSYS spring endpoint locations.
  3. Distance from each reference location to the centroid of the same-class predictions
     (for ITL, the centroid on the same side), i.e. agreement at the level of the attachment region.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import LIGAMENTS, OUT, out_dir, write_json

import cases  # noqa: E402

O = out_dir("a08_convention_posthoc")
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}


def main():
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    rows = []
    for (fold, m), g in pr.groupby(["fold", "method"]):
        for _, r in ref.iterrows():
            p = g[(g.level == r.Vertebra) & (g.ligament == r.ProposedLigament)][["x", "y", "z"]].to_numpy()
            if not len(p):
                continue
            x0 = np.array([r.X_mm, r.Y_mm, r.Z_mm])
            d = p - x0
            j = int(np.argmin(np.linalg.norm(d, axis=1)))
            if r.ProposedLigament == "ITL":
                cx = r.X_mm - r.dx_from_x_centroid_mm
                side = p[(p[:, 0] >= cx) == (r.X_mm >= cx)]
                cen = side.mean(0) if len(side) else p.mean(0)
            else:
                cen = p.mean(0)
            rows.append({"fold": fold, "method": m, "LocationID": r.LocationID, "level": r.Vertebra, "ligament": r.ProposedLigament,
                         "nearest_mm": float(np.linalg.norm(d[j])), "abs_dLR_mm": abs(d[j, 0]), "abs_dAP_mm": abs(d[j, 1]),
                         "abs_dSI_mm": abs(d[j, 2]), "dSI_mm": d[j, 2], "centroid_mm": float(np.linalg.norm(cen - x0))})
    df = pd.DataFrame(rows)
    df.to_csv(O / "axis_decomposition_points.csv", index=False)
    ax = df.groupby(["method", "ligament"])[["nearest_mm", "abs_dLR_mm", "abs_dAP_mm", "abs_dSI_mm", "centroid_mm"]].mean().round(3)
    ax.to_csv(O / "axis_decomposition_by_class.csv")
    # annotation convention in the training data
    tr = []
    for pat, lvs in COHORT.items():
        for lv in lvs:
            v, g = cases.mesh(pat, lv, "vtk"), cases.landmarks(pat, lv)
            lo, hi = v.min(0), v.max(0)
            for lig in LIGAMENTS:
                pts = g.get(lig)
                if pts is None:
                    continue
                n = (pts - lo) / (hi - lo)
                for q in n:
                    tr.append({"source": "training expert annotations", "vertebra": f"{pat}_{lv}", "ligament": lig,
                               "z_n": q[2], "y_n": q[1], "u_lateral": abs(q[0] - 0.5)})
    ext = pd.DataFrame({"source": "ANSYS spring endpoints", "vertebra": ref.Vertebra, "ligament": ref.ProposedLigament,
                        "z_n": ref.z_n, "y_n": ref.y_n, "u_lateral": ref.u_lateral})
    conv = pd.concat([pd.DataFrame(tr), ext], ignore_index=True)
    conv.to_csv(O / "convention_points.csv", index=False)
    summ = conv.groupby(["ligament", "source"]).agg(points=("z_n", "size"), vertebrae=("vertebra", "nunique"),
                                                    z_n_mean=("z_n", "mean"), z_n_sd=("z_n", "std"),
                                                    u_mean=("u_lateral", "mean"), y_n_mean=("y_n", "mean")).reset_index()
    summ["points_per_vertebra"] = summ.points / summ.vertebrae
    summ.round(3).to_csv(O / "convention_summary.csv", index=False)
    rl = df[df.method == "GCZ-RL"]
    write_json(O / "posthoc_summary.json", {
        "label": "post hoc, not prespecified",
        "share_of_SI_in_nearest_distance_ALL_PLL": float((rl[rl.ligament.isin(["ALL", "PLL"])].abs_dSI_mm.mean()
                                                          / rl[rl.ligament.isin(["ALL", "PLL"])].nearest_mm.mean())),
        "by_class_GCZRL": ax.loc["GCZ-RL"].to_dict("index")})
    print(ax.loc[["GCZ", "GCZ-RL"]].to_string())
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
