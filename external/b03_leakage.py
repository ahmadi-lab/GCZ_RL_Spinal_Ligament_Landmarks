"""B03 - Independence and leakage analysis of the revised candidate landmarks.

Three quantities are kept apart:
  (1) model error: distance from each candidate to the nearest same-class prediction of GCZ / GCZ-RL (b02);
  (2) expert proximity: distance from each candidate to the nearest same-class expert annotation of the
      SpineToolkit lumbar vertebrae (S01-S03) after rigid registration to the ANSYS vertebra, for
      (2a) the atlas vertebra selected by GCZ in each fold, transferred with the GCZ alignment itself
          (the expert pattern that GCZ uses to predict), and
      (2b) every same-level training vertebra, registered independently (centroid alignment + ICP);
  (3) registration accuracy: mean symmetric surface distance of these alignments (and the GCZ atlas
      residuals of a06).
These are different measurements; none of them is a localization error of the other.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import BASE, FINAL, MS_DIR, LEVELS, OUT, out_dir, write_json

import cases  # noqa: E402
import gcz  # noqa: E402
from data_io import SOURCE_ID, SUBJECT_CODE  # noqa: E402
from a06_predict import COHORT, predict_one  # noqa: E402

O = out_dir("b03_leakage")
FOLDS = json.loads((BASE / "part2_patient_loso_14" / "outputs" / "fold_details.json").read_text())


def sym_dist(a, b):
    return float(0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()))


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    V = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) @ R0.T + t0 for lv in LEVELS}
    rows, reg = [], []
    # (2a) GCZ's own atlas transfer in each fold
    for fold in FOLDS:
        keys = [(SOURCE_ID[s], lv) for s in fold["training_subjects"] for lv in COHORT[s]]
        train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in keys}
        thr = gcz.build_thresholds(train)
        fb = gcz.build_fallback_template(train, next(k for k in keys if k[1] == "L3"), dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
        for i, lv in enumerate(LEVELS):
            v = V[lv]
            _, best, qres, fres, r, t = predict_one(v, train, thr, fb, 1000 + i)
            gt = train[best]["gt"]
            reg.append({"kind": "GCZ atlas (fold alignment)", "fold": fold["fold"], "level": lv, "source": f"{SUBJECT_CODE[best[0]]}_{best[1]}",
                        "residual_mm": fres, "symmetric_surface_distance_mm": sym_dist(gcz.apply(r, t, train[best]["verts"]), v)})
            for c in ref[ref.Vertebra == lv].itertuples():
                pts = gt.get(c.ProposedLigament)
                if pts is None:
                    continue
                tr = gcz.apply(r, t, pts)
                rows.append({"kind": "GCZ atlas transfer", "fold": fold["fold"], "CandidateID": c.CandidateID, "level": lv, "ligament": c.ProposedLigament,
                             "source": f"{SUBJECT_CODE[best[0]]}_{best[1]}",
                             "proximity_mm": float(np.linalg.norm(tr - [c.X_mm, c.Y_mm, c.Z_mm], axis=1).min())})
        print(fold["fold"], "done", flush=True)
    # (2b) independent registration of every same-level training vertebra
    for lv in LEVELS:
        v = V[lv]
        for pat in ("Verse005", "Verse561", "Verse581"):
            if cases.mesh(pat, lv, "vtk") is None:
                continue
            b = cases.mesh(pat, lv, "vtk")
            gt = cases.landmarks(pat, lv)
            src = b - b.mean(0) + v.mean(0)                         # centroid alignment, then rigid ICP
            r, t = gcz.icp(src, v, n_sub=5000, max_iter=150, tol=1e-6, seed=7)
            al = gcz.apply(r, t, src)
            reg.append({"kind": "same-level registration", "fold": "", "level": lv, "source": f"{SUBJECT_CODE[pat]}_{lv}",
                        "residual_mm": float(cKDTree(v).query(al)[0].mean()), "symmetric_surface_distance_mm": sym_dist(al, v)})
            for c in ref[ref.Vertebra == lv].itertuples():
                pts = gt.get(c.ProposedLigament)
                if pts is None:
                    continue
                tr = gcz.apply(r, t, pts - b.mean(0) + v.mean(0))
                rows.append({"kind": "same-level registration", "fold": "", "CandidateID": c.CandidateID, "level": lv, "ligament": c.ProposedLigament,
                             "source": f"{SUBJECT_CODE[pat]}_{lv}",
                             "proximity_mm": float(np.linalg.norm(tr - [c.X_mm, c.Y_mm, c.Z_mm], axis=1).min())})
    prox = pd.DataFrame(rows)
    regd = pd.DataFrame(reg)
    prox.to_csv(O / "expert_proximity.csv", index=False)
    regd.to_csv(O / "registration_accuracy.csv", index=False)
    # model error per candidate (b02) next to the proximities
    pts = pd.read_csv(OUT / "b02_score" / "reference_point_distances.csv")
    me = pts.pivot_table(index=["fold", "CandidateID"], columns="method", values="nearest_pred_mm").reset_index()
    atl = prox[prox.kind == "GCZ atlas transfer"][["fold", "CandidateID", "proximity_mm"]].rename(columns={"proximity_mm": "atlas_transfer_proximity_mm"})
    best = (prox[prox.kind == "same-level registration"].groupby("CandidateID").proximity_mm.min().rename("closest_registered_expert_mm").reset_index())
    mean_ = (prox[prox.kind == "same-level registration"].groupby("CandidateID").proximity_mm.mean().rename("mean_registered_expert_mm").reset_index())
    comb = me.merge(atl, on=["fold", "CandidateID"], how="left").merge(best, on="CandidateID").merge(mean_, on="CandidateID")
    comb = comb.merge(ref[["CandidateID", "ProposedLigament", "Vertebra"]], on="CandidateID")
    comb.to_csv(O / "candidate_error_vs_proximity.csv", index=False)
    summ = {
        "model_error_GCZ_mm": float(comb["GCZ"].mean()), "model_error_GCZRL_mm": float(comb["GCZ-RL"].mean()),
        "proximity_to_GCZ_atlas_transfer_mm": float(comb.atlas_transfer_proximity_mm.mean()),
        "proximity_to_closest_registered_expert_mm": float(comb.drop_duplicates("CandidateID").closest_registered_expert_mm.mean()),
        "proximity_to_registered_expert_mean_over_subjects_mm": float(comb.drop_duplicates("CandidateID").mean_registered_expert_mm.mean()),
        "proximity_by_class_closest_mm": comb.drop_duplicates("CandidateID").groupby("ProposedLigament").closest_registered_expert_mm.mean().round(3).to_dict(),
        "atlas_transfer_proximity_by_class_mm": comb.groupby("ProposedLigament").atlas_transfer_proximity_mm.mean().round(3).to_dict(),
        "model_error_by_class_GCZRL_mm": comb.groupby("ProposedLigament")["GCZ-RL"].mean().round(3).to_dict(),
        "share_candidates_within_1mm_of_atlas_transfer_pct": float(100 * (comb.atlas_transfer_proximity_mm <= 1).mean()),
        "share_candidates_within_2mm_of_closest_registered_expert_pct": float(100 * (comb.drop_duplicates("CandidateID").closest_registered_expert_mm <= 2).mean()),
        "registration_symmetric_distance_mm": regd.groupby("kind").symmetric_surface_distance_mm.agg(["mean", "min", "max"]).round(3).to_dict("index"),
        "correlation_atlas_proximity_vs_GCZ_error": float(comb[["atlas_transfer_proximity_mm", "GCZ"]].corr().iloc[0, 1]),
    }
    write_json(O / "leakage_summary.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
