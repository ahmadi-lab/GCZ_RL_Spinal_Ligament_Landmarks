"""C30 - Numbers of the Experimental diagnosis used in the manuscript (c28 replay of the reported and the earlier run, QC subsets), in one file.

Reads only stored outputs (a06: reported run, one entry per surface point; a06_predict_triangle_soup_20261129: earlier run with
repeated vertices; c28, c11, b03, b01) and the metric code of c02; writes outputs/c30_experimental_numbers/numbers.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LEVELS, OUT, out_dir, write_json
import c02_score_all as c2
import a06_predict as a6

O = out_dir("c30_experimental_numbers")
RUNS = {"earlier": OUT / "a06_predict_triangle_soup_20261129", "reported": OUT / "a06_predict"}


def tip_distance(v, p):
    cx = v[:, 0].mean()
    tl, tr = v[v[:, 0].argmax()], v[v[:, 0].argmin()]
    return np.array([np.linalg.norm(q - (tl if q[0] >= cx else tr)) for q in p])


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    ext, _ = a6.external_vertices()
    N = {"runs": {}}
    for run, d in RUNS.items():
        P = c2.load(d / "predictions.csv", ["GCZ", "GCZ-RL"])
        C, D = c2.case_table(P, c2.gt_of(ref), "all")
        S = c2.summary_rows(C, D, c2.CLASSES)
        per = C[~C.missing_prediction].groupby(["method", "ligament"]).mae_mm.mean().unstack(0)
        pr = pd.read_csv(d / "predictions.csv")
        itl = {}
        for m in ("GCZ", "GCZ-RL"):
            q = pr[(pr.method == m) & (pr.ligament == "ITL")]
            dd = np.concatenate([tip_distance(ext[lv][0], g[["x", "y", "z"]].to_numpy()) for lv, g in q.groupby("level")])
            itl[m] = {"median": float(np.median(dd)), "min": float(dd.min()), "max": float(dd.max())}
        z = pd.read_csv(d / "zone_sizes.csv")
        N["runs"][run] = {"macro": {m: float(S[S.method == m].macro_mae_mm.mean()) for m in ("GCZ", "GCZ-RL")},
                          "macro_fold_range": {m: [float(S[S.method == m].macro_mae_mm.min()), float(S[S.method == m].macro_mae_mm.max())] for m in ("GCZ", "GCZ-RL")},
                          "per_class": {m: per[m].round(6).to_dict() for m in ("GCZ", "GCZ-RL")},
                          "itl_to_tip_mm": itl, "itl_zone_entries_median": float(z[z.ligament == "ITL"].zone_vertices.median())}
        a = pd.read_csv(d / "atlas_diagnostics.csv")
        N["runs"][run]["atlas"] = a.atlas_code.tolist()
        N["runs"][run]["full_icp_residual_mm"] = a.full_icp_residual_mm.round(6).tolist()
    N["registration_identical"] = (N["runs"]["earlier"]["atlas"] == N["runs"]["reported"]["atlas"]
                                   and np.allclose(N["runs"]["earlier"]["full_icp_residual_mm"], N["runs"]["reported"]["full_icp_residual_mm"]))
    others = [c for c in c2.CLASSES if c != "ITL"]
    N["max_abs_class_change_except_itl_mm"] = float(max(abs(N["runs"]["reported"]["per_class"][m][c] - N["runs"]["earlier"]["per_class"][m][c])
                                                       for m in ("GCZ", "GCZ-RL") for c in others))
    q = ref[ref.ProposedLigament == "ITL"]
    dd = np.concatenate([tip_distance(ext[lv][0], g[["X_mm", "Y_mm", "Z_mm"]].to_numpy()) for lv, g in q.groupby("Vertebra")])
    N["itl_candidates_to_tip_mm"] = {"median": float(np.median(dd)), "min": float(dd.min()), "max": float(dd.max())}
    qs = json.loads((OUT / "c11_anatomical_qc" / "anatomical_qc_summary.json").read_text())
    N["itl_expert_tip_median_mm"] = qs.get("ITL_expert_tip_distance_mm", {}).get("median")
    lk = json.loads((OUT / "b03_leakage" / "leakage_summary.json").read_text())
    N["expert_proximity_bound_mm"] = lk["proximity_to_closest_registered_expert_mm"]
    N["candidates_within_2mm_of_expert_pct"] = lk["share_candidates_within_2mm_of_closest_registered_expert_pct"]
    D28 = OUT / "c28_gczrl_correction_diagnosis"
    for run, sub in (("earlier", D28 / "earlier_triangle_soup"), ("reported", D28)):
        s = json.loads((sub / "summary.json").read_text())
        N["runs"][run]["stages"] = s["stages"]
        N["runs"][run]["matching"] = s["matching"]
        fs = pd.read_csv(sub / "feature_shift.csv").set_index("feature")
        N["runs"][run]["features"] = {f: {"outside_exp_pct": float(fs.loc[f, "outside_training_range_experimental_pct"]),
                                          "outside_ea_pct": float(fs.loc[f, "outside_training_range_expert_annotated_heldout_pct"]),
                                          "abs_z_exp": float(fs.loc[f, "abs_z_median_experimental"])} for f in fs.index}
        qc = pd.read_csv(sub / "qc_subsets.csv")
        N["runs"][run]["qc"] = {f"{r.subset}|{r.method}": {"macro": r.macro_mae_mm_mean, "points": int(r.points), "classes": int(r.classes),
                                                          "better": int(r.cases_gczrl_better), "worse": int(r.cases_gczrl_worse), "equal": int(r.cases_equal)}
                                for r in qc.itertuples()}
        z = pd.read_csv(sub / "reference_to_zone_by_class.csv").set_index("ligament")
        N["runs"][run]["ref_to_zone_median_mm"] = z["Experimental"].to_dict()
        N["frames"] = s["frames"]
    write_json(O / "numbers.json", N)
    print(json.dumps({k: N["runs"][k]["macro"] for k in RUNS}, indent=1), N["registration_identical"], N["max_abs_class_change_except_itl_mm"],
          N["itl_candidates_to_tip_mm"], N["itl_expert_tip_median_mm"])


if __name__ == "__main__":
    main()
