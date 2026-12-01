"""C25 - Why GCZ and GCZ-RL have high and nearly identical errors on the Experimental Dataset (diagnosis only; nothing is refitted,
no reference coordinate is changed). Four checks, from the frozen predictions and the earlier audits:

1. Coordinate frames, orientation, registration: candidates and predictions on the target surface; size of the rigid transform from
   the training frame to the Experimental frame; full-ICP residuals and surface distances of the fold alignments; axial rotation of the
   vertebrae; side labels against the coordinates.
2. Matching: share of matched pairs whose prediction lies on the other side of the candidate (bilateral classes); error with matching
   restricted to the candidate's side.
3. CL and ITL: distance of the candidates from the facet joint and the transverse-process tip against the expert annotations; errors by
   anatomical QC status; the expert-proximity bound (distance from each candidate to the closest registered expert annotation of its
   class, i.e. the error of a method that reproduced the expert annotation convention exactly).
4. Residual correction: selected blend weights (alpha = 0 means no correction), size of the applied corrections, and their effect.
Writes outputs/c25_experimental_diagnosis/{summary.json, by_class.csv}.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir, write_json
from c18_sld_diagnose import experimental_meshes_merged

O = out_dir("c25_experimental_diagnosis")
P2 = BASE / "part2_patient_loso_14" / "outputs"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
xyz = lambda s: np.array([float(v) for v in s.split(";")])  # noqa: E731


def main():
    res = {}
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    qc = pd.read_csv(OUT / "c11_anatomical_qc" / "anatomical_qc_table.csv")
    qs = json.loads((OUT / "c11_anatomical_qc" / "anatomical_qc_summary.json").read_text())
    atl = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    reg = pd.read_csv(OUT / "b03_leakage" / "registration_accuracy.csv")
    lk = json.loads((OUT / "b03_leakage" / "leakage_summary.json").read_text())
    pe = pd.read_csv(OUT / "c12_error_analysis" / "experimental_point_errors.csv")
    pl = pd.read_csv(OUT / "c09_error_analysis" / "experimental_gczrl_per_landmark.csv")
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    orient = pd.read_csv(OUT / "c23_sld_orientation" / "orientation_diagnosis.csv")
    sel = pd.read_csv(P2 / "table_P2_6_selected_models.csv")

    # ---------------------------------------------------------------- 1. frames, orientation, registration
    M = experimental_meshes_merged()
    on = {}
    for m in ("GCZ", "GCZ-RL"):
        d = [float(cKDTree(M[lv][0]).query(g[["x", "y", "z"]].to_numpy())[0].max()) for lv, g in pr[pr.method == m].groupby("level")]
        on[m] = max(d)
    cand = max(float(cKDTree(M[lv][0]).query(g[["X_mm", "Y_mm", "Z_mm"]].to_numpy())[0].max()) for lv, g in ref.groupby("Vertebra"))
    g = reg[reg.kind == "GCZ atlas (fold alignment)"]
    ex = orient[orient.dataset == "Experimental"]
    ea = orient[orient.dataset == "Expert-Annotated"]
    res["1_frames"] = {
        "candidates_max_distance_to_surface_vertex_mm": cand, "predictions_max_distance_to_surface_vertex_mm": on,
        "training_to_experimental_translation_mm": [float(atl.icp_translation_mm.min()), float(atl.icp_translation_mm.max())],
        "training_to_experimental_rotation_deg": [float(atl.icp_rotation_angle_deg.min()), float(atl.icp_rotation_angle_deg.max())],
        "full_icp_residual_mm": [float(atl.full_icp_residual_mm.min()), float(atl.full_icp_residual_mm.max())],
        "alignment_symmetric_surface_distance_mm": [float(g.symmetric_surface_distance_mm.min()), float(g.symmetric_surface_distance_mm.max())],
        "axial_rotation_deg_experimental": [float(ex.surface_axial_rotation_deg.min()), float(ex.surface_axial_rotation_deg.max())],
        "axial_rotation_deg_expert_annotated": [float(ea.surface_axial_rotation_deg.min()), float(ea.surface_axial_rotation_deg.max())],
        "side_labels_consistent": f"{int(qc.side_consistent.fillna(True).astype(bool).sum())} of {len(qc)} (all {int(qc.Side.notna().sum())} with a side label)",
        "same_level_atlas_in_folds": int((atl.atlas_code.str.split("_").str[-1] == atl.level).sum()), "fold_vertebra_predictions": len(atl)}

    # ---------------------------------------------------------------- 2. matching (bilateral classes, side of the matched prediction)
    cx = {lv: float(M[lv][0][:, 0].mean()) for lv in M}
    pl["ref_side"] = np.sign(pl.ref_x - pl.vertebra.map(cx))
    pl["pred_side"] = np.sign(pl.corr_x - pl.vertebra.map(cx))
    bil = pl[pl.ligament.isin(["ITL", "CL"])]
    cross = float((bil.ref_side != bil.pred_side).mean() * 100)
    rows = []
    for (fold, lv, lig), q in pr[(pr.method == "GCZ-RL") & pr.ligament.isin(["ITL", "CL"])].groupby(["fold", "level", "ligament"]):
        c = ref[(ref.Vertebra == lv) & (ref.Ligament == lig)]
        P, R = q[["x", "y", "z"]].to_numpy(), c[["X_mm", "Y_mm", "Z_mm"]].to_numpy()
        ps, rs = np.sign(P[:, 0] - cx[lv]), np.sign(R[:, 0] - cx[lv])
        D = np.linalg.norm(R[:, None] - P[None], axis=2)
        i, j = linear_sum_assignment(D)
        Ds = D + 1e3 * (rs[:, None] != ps[None])
        i2, j2 = linear_sum_assignment(Ds)
        rows.append({"fold": fold, "level": lv, "ligament": lig, "free": float(D[i, j].mean()), "side_restricted": float(D[i2, j2].mean())})
    sr = pd.DataFrame(rows)
    res["2_matching"] = {"matching": "one-to-one Hungarian within vertebra and class (code/ligament/metrics.py)",
                         "ITL_CL_pairs_with_prediction_on_other_side_pct": cross,
                         "ITL_CL_mae_free_vs_side_restricted_mm": [float(sr.free.mean()), float(sr.side_restricted.mean())]}

    # ---------------------------------------------------------------- 3. CL and ITL, QC status, expert-proximity bound
    cl, it = qc[qc.Ligament_provisional == "CL"], qc[qc.Ligament_provisional == "ITL"]
    by_qc = pe.groupby("Anatomical_QC_Status")[["GCZ_Error_mm", "GCZ_RL_Error_mm"]].mean()
    res["3_cl_itl"] = {
        "CL_distance_to_articulating_vertebra_mm": {"median": float(cl.CL_distance_to_articulating_mm.median()),
                                                    "range": [float(cl.CL_distance_to_articulating_mm.min()), float(cl.CL_distance_to_articulating_mm.max())],
                                                    "expert_p95": qs["CL_expert_p95_mm"]},
        "ITL_distance_to_tip_mm": {"range": [float(it.ITL_tip_distance_mm.min()), float(it.ITL_tip_distance_mm.max())], "expert_p95": qs.get("ITL_expert_p95_mm")},
        "qc_counts": qc.QC_status.value_counts().to_dict(),
        "error_by_qc_status_mm": by_qc.round(3).to_dict(orient="index"),
        "expert_proximity_bound_mm": lk["proximity_to_closest_registered_expert_mm"],
        "candidates_within_2mm_of_any_registered_expert_point_pct": lk["share_candidates_within_2mm_of_closest_registered_expert_pct"]}

    # ---------------------------------------------------------------- 4. residual correction
    a0 = sel[sel.alpha == 0]
    corr = pl.correction_mm
    res["4_residual"] = {
        "class_fold_selections_with_alpha_0": f"{len(a0)} of {len(sel)} ({', '.join(f'{r.ligament} {r.held_out_subject}' for r in a0.itertuples())})",
        "experimental_correction_mm": {"median": float(corr.median()), "p90": float(corr.quantile(0.9)), "max": float(corr.max()),
                                       "share_below_0.01mm_pct": float((corr < 0.01).mean() * 100)},
        "effect_counts": pl["class"].value_counts().to_dict(),
        "macro_mae_GCZ_vs_GCZRL_mm": [5.64, 5.72]}

    # ---------------------------------------------------------------- per class
    bc = []
    prox = lk["proximity_by_class_closest_mm"]
    for lig in CLASSES:
        q = pe[pe.Ligament == lig]
        bc.append({"class": lig, "candidates": int((ref.Ligament == lig).sum()), "GCZ_error_mm": q.GCZ_Error_mm.mean(), "GCZRL_error_mm": q.GCZ_RL_Error_mm.mean(),
                   "expert_proximity_bound_mm": prox[lig], "share_QC_consistent_pct": float((qc[qc.Ligament_provisional == lig].QC_status == "consistent").mean() * 100),
                   "median_correction_mm": float(pl[pl.ligament == lig].correction_mm.median()),
                   "alpha_by_fold": ", ".join(f"{r.held_out_subject}={r.alpha:g}" for r in sel[sel.ligament == lig].itertuples())})
    pd.DataFrame(bc).to_csv(O / "by_class.csv", index=False)
    write_json(O / "summary.json", res)
    pd.set_option("display.width", 200)
    print(json.dumps(res, indent=1, default=str))
    print(pd.DataFrame(bc).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
