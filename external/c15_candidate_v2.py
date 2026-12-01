"""C15 - Audit of the 29 footprint-guided CL and ITL candidates (package CL_ITL_Expert_Neighborhood_Review_20261125) and the
versioned candidate dataset of the Experimental Dataset.

Nothing in the frozen evaluation reference (b01_revised/reference_revised.csv, version 1) is changed; it is copied unchanged,
with its checksum, as an immutable version. Version 2 replaces the coordinates of the 29 CL and ITL candidates by the
package's proposed positions and keeps the other 40 candidates of version 1. No prediction is read here.

Checks of every proposed point: identifier and labels against version 1; coordinates; vertex of its own reconstructed surface
(with the package's vertex index); nearest surface is its own vertebra; side; CL distance to the articulating vertebra and
superior/inferior orientation; ITL distance to the tip of its transverse process; normalized position against the expert
distribution; calibrated region; distinctness. Provenance: the package's "nearest expert" points are compared with the expert
annotations of the training subjects transferred by the independent same-level registration of b03 and by GCZ's own atlas
alignment in every fold (the alignment from which GCZ and GCZ-RL predict).
Writes outputs/c15_candidate_v2/: Experimental_Candidate_Dataset_20261125.csv, Experimental_Reference_v1_frozen_20261124.csv,
reference_candidate_v2.csv (scoring format), candidate_v2_qc.csv, provenance.csv, summary.json.
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, sha256, write_json

import cases  # noqa: E402
import gcz  # noqa: E402
from data_io import SOURCE_ID, SUBJECT_CODE  # noqa: E402
from a06_predict import COHORT, predict_one  # noqa: E402
import c11_anatomical_qc as c11  # noqa: E402  (tip distance, expert ITL tips, calibrated thresholds, Mahalanobis threshold)

O = out_dir("c15_candidate_v2")
import os  # noqa: E402
from pathlib import Path  # noqa: E402
PKG = Path(os.environ.get("GCZRL_CANDIDATES_V2", Path(__file__).resolve().parent / "candidates_v2"))   # not redistributed
ORDER = ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
FOLDS = json.loads((BASE / "part2_patient_loso_14" / "outputs" / "fold_details.json").read_text())
VERSION_V1, VERSION_V2 = "v1 frozen 2026-11-24 (evaluation reference)", "v2 exploratory 2026-11-25 (footprint-guided CL/ITL; not clinically verified)"


def norm(p, v):
    lo, hi = v.min(0), v.max(0)
    return (p - lo) / (hi - lo)


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    v1_sha = sha256(OUT / "b01_revised" / "reference_revised.csv")
    assert v1_sha == audit["reference_revised_sha256"], "frozen reference changed"
    new = pd.read_csv(PKG / "CL_ITL_29_expert_neighborhood_candidates_REVIEW_ONLY.csv")
    a69 = pd.read_csv(PKG / "ALL_69_anatomical_footprint_review_NOT_FOR_EVALUATION.csv")
    prop11 = pd.read_csv(OUT / "c11_anatomical_qc" / "proposed_annotation_revision_NOT_APPROVED.csv").set_index("CandidateID")
    ex = pd.read_csv(OUT / "c03_label_audit" / "expert_points_training.csv")
    R = ref.set_index("CandidateID")
    N = new.set_index("CandidateID")
    A = a69.set_index("CandidateID")
    S = {lv: (np.asarray(m.vertices, float), np.asarray(m.faces)) for lv in LEVELS
         for m in [trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)]}
    T = {lv: cKDTree(v) for lv, (v, _) in S.items()}

    # ------------------------------------------------------------- identity of the package
    pkg = {"files_sha256": {p.name: sha256(p) for p in sorted(PKG.glob("*")) if p.is_file()},
           "ids_unique": bool(N.index.is_unique), "ids_in_v1": bool(set(N.index) <= set(R.index)), "n_proposed": len(N),
           "classes": N.Ligament.value_counts().to_dict(),
           "labels_equal_v1": bool((N.Ligament == R.loc[N.index, "ProposedLigament"]).all() and (N.Vertebra == R.loc[N.index, "Vertebra"]).all()
                                   and (N.Part.fillna("") == R.loc[N.index, "Part"].fillna("")).all()),
           "all69_rows": len(A), "all69_frozen_columns_equal_v1_mm": float(np.abs(A[["original_frozen_X_mm", "original_frozen_Y_mm", "original_frozen_Z_mm"]].values
                                                                                  - R.loc[A.index, ["X_mm", "Y_mm", "Z_mm"]].values).max()),
           "all69_unchanged_equal_v1_mm": float(np.abs(A[~A.altered_for_review][["suggested_review_X_mm", "suggested_review_Y_mm", "suggested_review_Z_mm"]].values
                                                       - R.loc[A[~A.altered_for_review].index, ["X_mm", "Y_mm", "Z_mm"]].values).max()),
           "all69_altered_equal_29_mm": float(np.abs(A[A.altered_for_review][["suggested_review_X_mm", "suggested_review_Y_mm", "suggested_review_Z_mm"]].values
                                                     - N.loc[A[A.altered_for_review].index, ["proposed_X_mm", "proposed_Y_mm", "proposed_Z_mm"]].values).max())}
    prev = N[["previous_X_mm", "previous_Y_mm", "previous_Z_mm"]].values
    pkg["package_previous_vs_v1_max_mm"] = float(np.linalg.norm(prev - R.loc[N.index, ["X_mm", "Y_mm", "Z_mm"]].values, axis=1).max())
    d11 = np.linalg.norm(prev - prop11.loc[N.index, ["proposed_x", "proposed_y", "proposed_z"]].values, axis=1)
    pkg["package_previous_equal_c11_proposal"] = int((d11 < 1e-6).sum())
    pkg["package_previous_vs_c11_proposal_max_mm"] = float(d11.max())
    pkg["note"] = ("the package's 'previous' coordinates and 'movement_from_previous_mm' refer to the unapproved c11 proposals, not to the "
                   "frozen evaluation reference; the displacement from the evaluation reference is given in reference_displacement_mm")

    # ------------------------------------------------------------- expert distributions and transfers
    cl_ex = ex[(ex.ligament == "CL") & ex.part.isin(["S", "I"])]
    cl_p95 = float(np.nanquantile(np.where(cl_ex.part == "S", cl_ex.d_cranial_neighbor_mm, cl_ex.d_caudal_neighbor_mm), 0.95))
    itl_tips = c11.expert_itl_tips()
    itl_p95 = float(np.quantile(itl_tips, 0.95))
    thr = c11.thresholds_all_lumbar()
    region = {(lv, lig): cKDTree(gcz.candidate_vertices(S[lv][0], lig, thr)) for lv in LEVELS for lig in ("CL", "ITL")}
    from sklearn.covariance import MinCovDet
    maha = {}
    for lig, part in (("CL", "S"), ("CL", "I"), ("ITL", "*")):
        g = ex[(ex.ligament == lig) & ((ex.part == part) if part != "*" else True)]
        X = g[["u", "y_n", "z_n"]].to_numpy(float)
        maha[(lig, part)] = MinCovDet(random_state=0).fit(X)
    # same-level registration of every training vertebra (b03, seed 7): transferred expert points with labels
    sl = []
    for lv in LEVELS:
        v = S[lv][0]
        for pat in ("Verse005", "Verse561", "Verse581"):
            b = cases.mesh(pat, lv, "vtk")
            if b is None:
                continue
            src = b - b.mean(0) + v.mean(0)
            r, t = gcz.icp(src, v, n_sub=5000, max_iter=150, tol=1e-6, seed=7)
            for lig, pts in (cases.landmarks(pat, lv) or {}).items():
                for q in np.atleast_2d(gcz.apply(r, t, np.atleast_2d(pts) - b.mean(0) + v.mean(0))):
                    sl.append({"level": lv, "subject": pat, "ligament": lig, "x": q[0], "y": q[1], "z": q[2]})
    SL = pd.DataFrame(sl)
    # GCZ's own atlas alignment in every fold (b03 2a / a06 seeds)
    atl = []
    for fold in FOLDS:
        keys = [(SOURCE_ID[s2], lv) for s2 in fold["training_subjects"] for lv in COHORT[s2]]          # as in b03 (2a)
        train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in keys}
        th = gcz.build_thresholds(train)
        fb = gcz.build_fallback_template(train, next(k for k in keys if k[1] == "L3"), dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
        for i, lv in enumerate(LEVELS):
            _, best, _, _, r, t = predict_one(S[lv][0], train, th, fb, 1000 + i)
            for lig, pts in (train[best]["gt"] or {}).items():
                for q in np.atleast_2d(gcz.apply(r, t, np.atleast_2d(pts))):
                    atl.append({"fold": fold["fold"], "level": lv, "atlas": f"{SUBJECT_CODE[best[0]]}_{best[1]}", "ligament": lig, "x": q[0], "y": q[1], "z": q[2]})
        print(fold["fold"], "atlas transfer done", flush=True)
    AT = pd.DataFrame(atl)
    a06 = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    atlas_match = all(AT[(AT.fold == r_.fold) & (AT.level == r_.level)].atlas.iloc[0] == r_.atlas_code for r_ in a06.itertuples())

    # ------------------------------------------------------------- per-point QC of the proposed positions
    rows, prov = [], []
    for cid, n in N.iterrows():
        lv, lig = n.Vertebra, n.Ligament
        p = np.array([n.proposed_X_mm, n.proposed_Y_mm, n.proposed_Z_mm])
        p1 = R.loc[cid, ["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
        v = S[lv][0]
        d_own, vid = T[lv].query(p)
        d_other = min(float(T[o].query(p)[0]) for o in LEVELS if o != lv)
        mid = v[:, 0].mean()
        side = n.Side if isinstance(n.Side, str) else ""
        i = ORDER.index(lv)
        d_cran = float(T[ORDER[i - 1]].query(p)[0]) if ORDER[i - 1] in T else np.nan
        d_caud = float(T[ORDER[i + 1]].query(p)[0]) if ORDER[i + 1] in T else np.nan
        part = n.Part if n.Part in ("S", "I") else ""
        nn = norm(p[None], v)[0]
        u, yn, zn = abs(nn[0] - 0.5), nn[1], nn[2]
        g = ex[(ex.ligament == lig) & ((ex.part == part) if part else True)]
        in_range = all(g[k].quantile(0.025) <= val <= g[k].quantile(0.975) for k, val in (("u", u), ("y_n", yn), ("z_n", zn)))
        md = float(np.sqrt(maha[(lig, part or "*")].mahalanobis(np.array([[u, yn, zn]]))[0]))
        rec = {"CandidateID": cid, "Vertebra": lv, "Ligament": lig, "Part": part, "Side": side,
               "v1_X_mm": p1[0], "v1_Y_mm": p1[1], "v1_Z_mm": p1[2], "v2_X_mm": p[0], "v2_Y_mm": p[1], "v2_Z_mm": p[2],
               "reference_displacement_mm": float(np.linalg.norm(p - p1)), "package_movement_from_previous_mm": n.movement_from_previous_mm,
               "surface_vertex": bool(d_own < 1e-6), "vertex_id_matches_package": int(vid) == int(n.surface_mesh_vertex_id),
               "own_vertebra_nearest": bool(d_own < d_other), "side_consistent": (side == "L") == (p[0] - mid > 0) if side in ("L", "R") else None,
               "u": u, "y_n": yn, "z_n": zn, "in_expert_range": bool(in_range), "robust_mahalanobis": md, "mahalanobis_ok": md <= c11.MAHA_THR,
               "in_calibrated_region": bool(region[(lv, lig)].query(p)[0] < 1e-9)}
        if lig == "CL":
            art = d_cran if part == "S" else d_caud
            other = d_caud if part == "S" else d_cran
            rec.update({"CL_distance_to_articulating_mm": art, "CL_within_expert_p95": bool(art <= cl_p95),
                        "CL_orientation_consistent": bool(art < other) if np.isfinite(other) else bool(np.isfinite(art))})
        else:
            td, _ = c11.tip_distance(v, p)
            td1, _ = c11.tip_distance(v, p1)
            rec.update({"ITL_tip_distance_mm": td, "ITL_v1_tip_distance_mm": td1, "ITL_within_expert_p95": bool(td <= itl_p95)})
        rows.append(rec)
        # provenance: package nearest expert point against the transferred annotations
        e = np.array([n.nearest_expert_X_mm, n.nearest_expert_Y_mm, n.nearest_expert_Z_mm])
        cand = SL[(SL.level == lv) & (SL.ligament == lig)]
        dd = np.linalg.norm(cand[["x", "y", "z"]].to_numpy() - e, axis=1)
        j = int(np.argmin(dd))
        rec_p = {"CandidateID": cid, "package_expert_subject": n.expert_subject, "package_expert_label": n.expert_source_label,
                 "package_nearest_expert_distance_mm": n.nearest_expert_distance_mm,
                 "recomputed_distance_v2_to_package_expert_mm": float(np.linalg.norm(p - e)),
                 "package_expert_point_vs_same_level_transfer_mm": float(dd[j]), "same_level_subject_matched": cand.iloc[j].subject,
                 "v1_nearest_same_level_expert_mm": float(np.linalg.norm(cand[["x", "y", "z"]].to_numpy() - p1, axis=1).min()),
                 "v2_nearest_same_level_expert_mm": float(np.linalg.norm(cand[["x", "y", "z"]].to_numpy() - p, axis=1).min())}
        for fold in FOLDS:
            at = AT[(AT.fold == fold["fold"]) & (AT.level == lv) & (AT.ligament == lig)][["x", "y", "z"]].to_numpy()
            if len(at):
                rec_p[f"v1_to_gcz_atlas_transfer_{fold['fold']}_mm"] = float(np.linalg.norm(at - p1, axis=1).min())
                rec_p[f"v2_to_gcz_atlas_transfer_{fold['fold']}_mm"] = float(np.linalg.norm(at - p, axis=1).min())
        prov.append(rec_p)
    Q = pd.DataFrame(rows)
    PR = pd.DataFrame(prov)
    SL.to_csv(O / "transferred_expert_points_same_level.csv", index=False)
    AT.to_csv(O / "transferred_expert_points_gcz_atlas.csv", index=False)
    # which transfer produced the package's "nearest expert" points? (nearest transferred point of the same class and level)
    for name, tab, key in (("same_level", SL, None), ("gcz_atlas", AT, "fold")):
        dmin, src = [], []
        for cid, n in N.iterrows():
            e = np.array([n.nearest_expert_X_mm, n.nearest_expert_Y_mm, n.nearest_expert_Z_mm])
            cand = tab[(tab.level == n.Vertebra) & (tab.ligament == n.Ligament)]
            dd = np.linalg.norm(cand[["x", "y", "z"]].to_numpy() - e, axis=1)
            j = int(np.argmin(dd))
            dmin.append(float(dd[j]))
            src.append(str(cand.iloc[j][key]) if key else str(cand.iloc[j]["subject"]))
        PR[f"package_expert_vs_{name}_mm"], PR[f"package_expert_nearest_{name}_source"] = dmin, src
    # mesh indexing of the package's vertex ids: processed (merged) mesh
    proc = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=True).vertices, float) for lv in LEVELS}
    Q["vertex_id_matches_processed_mesh"] = [bool(np.linalg.norm(proc[r_.Vertebra][int(N.loc[r_.CandidateID, "surface_mesh_vertex_id"])]
                                                                - [r_.v2_X_mm, r_.v2_Y_mm, r_.v2_Z_mm]) < 1e-6)
                                             if int(N.loc[r_.CandidateID, "surface_mesh_vertex_id"]) < len(proc[r_.Vertebra]) else False
                                             for r_ in Q.itertuples()]
    # distinctness within each vertebra of version 2
    v2 = ref.copy()
    v2 = v2.set_index("CandidateID")
    v2.loc[N.index, ["X_mm", "Y_mm", "Z_mm"]] = N[["proposed_X_mm", "proposed_Y_mm", "proposed_Z_mm"]].values
    v2 = v2.reset_index()
    mind = []
    for cid in Q.CandidateID:
        lv = R.loc[cid, "Vertebra"]
        others = v2[(v2.Vertebra == lv) & (v2.CandidateID != cid)][["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
        mind.append(float(np.linalg.norm(others - v2.set_index("CandidateID").loc[cid, ["X_mm", "Y_mm", "Z_mm"]].to_numpy(float), axis=1).min()))
    Q["nearest_other_candidate_mm"] = mind
    geo_ok = Q.surface_vertex & Q.own_vertebra_nearest & Q.side_consistent.fillna(True).astype(bool) & (Q.nearest_other_candidate_mm > 1.0)
    conv = np.where(Q.Ligament == "CL", Q.get("CL_within_expert_p95", False) & Q.get("CL_orientation_consistent", False), Q.get("ITL_within_expert_p95", False))
    Q["geometric_QC"] = np.where(geo_ok, "passed", "failed")
    Q["convention_QC"] = np.where(conv.astype(bool), "consistent with expert convention", "not consistent with expert convention")
    Q["clinical_verification"] = "NOT VERIFIED: physician confirmation required"
    Q.to_csv(O / "candidate_v2_qc.csv", index=False)
    PR.to_csv(O / "provenance.csv", index=False)

    # ------------------------------------------------------------- versioned datasets
    shutil.copy2(OUT / "b01_revised" / "reference_revised.csv", O / "Experimental_Reference_v1_frozen_20261124.csv")
    v2.to_csv(O / "reference_candidate_v2.csv", index=False)
    qi = Q.set_index("CandidateID")
    out = []
    for c in ref.itertuples():
        ch = c.CandidateID in qi.index
        x = qi.loc[c.CandidateID] if ch else None
        out.append({"PointID": c.CandidateID, "Vertebra": c.Vertebra, "Ligament": c.ProposedLigament,
                    "Part": c.Part if isinstance(c.Part, str) else "", "Side": c.Side if isinstance(c.Side, str) else "",
                    "X_mm": x.v2_X_mm if ch else c.X_mm, "Y_mm": x.v2_Y_mm if ch else c.Y_mm, "Z_mm": x.v2_Z_mm if ch else c.Z_mm,
                    "Original_X_mm": c.X_mm, "Original_Y_mm": c.Y_mm, "Original_Z_mm": c.Z_mm,
                    "Proposed_X_mm": x.v2_X_mm if ch else "", "Proposed_Y_mm": x.v2_Y_mm if ch else "", "Proposed_Z_mm": x.v2_Z_mm if ch else "",
                    "Reference_displacement_mm": x.reference_displacement_mm if ch else 0.0,
                    "Source_of_anatomical_guidance": (f"surface vertex near transferred SpineToolkit expert footprint ({N.loc[c.CandidateID, 'expert_source_label']}); "
                                                      "package CL_ITL_Expert_Neighborhood_Review_20261125") if ch
                    else "unchanged v1: expert-guided candidate of package ANSYS_Crosses_Only_20261124",
                    "Geometric_QC_status": (f"{x.geometric_QC}; {x.convention_QC}") if ch else "v1 audit (c10, c11)",
                    "Clinical_verification_status": "NOT VERIFIED: physician confirmation required" if ch else "not independently verified (expert-guided candidate)",
                    "Candidate_version": VERSION_V2 if ch else "v1 unchanged in v2"})
    D = pd.DataFrame(out)
    D.to_csv(O / "Experimental_Candidate_Dataset_20261125.csv", index=False)
    summ = {"package": pkg, "v1_sha256": v1_sha, "v1_copy_sha256": sha256(O / "Experimental_Reference_v1_frozen_20261124.csv"),
            "v2_reference_sha256": sha256(O / "reference_candidate_v2.csv"), "v2_dataset_sha256": sha256(O / "Experimental_Candidate_Dataset_20261125.csv"),
            "changed_points": len(Q), "unchanged_points": int(len(ref) - len(Q)),
            "reference_displacement_mm": {k: float(f(Q.reference_displacement_mm)) for k, f in (("min", np.min), ("median", np.median), ("mean", np.mean), ("max", np.max))},
            "reference_displacement_by_class_mm": Q.groupby("Ligament").reference_displacement_mm.agg(["mean", "min", "max"]).round(3).to_dict("index"),
            "geometric_QC_passed": int((Q.geometric_QC == "passed").sum()),
            "surface_vertex": int(Q.surface_vertex.sum()), "vertex_id_matches_unprocessed_mesh": int(Q.vertex_id_matches_package.sum()),
            "vertex_id_matches_processed_mesh": int(Q.vertex_id_matches_processed_mesh.sum()), "own_vertebra": int(Q.own_vertebra_nearest.sum()),
            "side_consistent": int(Q.side_consistent.fillna(False).sum()), "nearest_other_candidate_min_mm": float(Q.nearest_other_candidate_mm.min()),
            "CL_within_expert_p95": int(Q.get("CL_within_expert_p95", pd.Series(dtype=bool)).fillna(False).sum()), "CL_n": int((Q.Ligament == "CL").sum()),
            "CL_orientation_consistent": int(Q.get("CL_orientation_consistent", pd.Series(dtype=bool)).fillna(False).sum()),
            "CL_distance_to_articulating_mm": {"median": float(Q.CL_distance_to_articulating_mm.median()), "max": float(Q.CL_distance_to_articulating_mm.max())},
            "CL_expert_p95_mm": cl_p95,
            "ITL_within_expert_p95": int(Q.get("ITL_within_expert_p95", pd.Series(dtype=bool)).fillna(False).sum()), "ITL_n": int((Q.Ligament == "ITL").sum()),
            "ITL_tip_distance_mm": {"v1_median": float(Q.ITL_v1_tip_distance_mm.median()), "v2_median": float(Q.ITL_tip_distance_mm.median()),
                                    "v2_max": float(Q.ITL_tip_distance_mm.max())}, "ITL_expert_p95_mm": itl_p95,
            "in_expert_range": int(Q.in_expert_range.sum()), "mahalanobis_ok": int(Q.mahalanobis_ok.sum()), "in_calibrated_region": int(Q.in_calibrated_region.sum()),
            "provenance": {"package_expert_points_reproduced_by_same_level_transfer": int((PR.package_expert_point_vs_same_level_transfer_mm < 0.01).sum()),
                           "max_difference_mm": float(PR.package_expert_point_vs_same_level_transfer_mm.max()),
                           "package_expert_points_within_0.01mm_of_gcz_atlas_transfer": int((PR.package_expert_vs_gcz_atlas_mm < 0.01).sum()),
                           "package_expert_vs_gcz_atlas_max_mm": float(PR.package_expert_vs_gcz_atlas_mm.max()),
                           "package_expert_vs_same_level_median_mm": float(PR.package_expert_vs_same_level_mm.median()),
                           "package_expert_vs_gcz_atlas_median_mm": float(PR.package_expert_vs_gcz_atlas_mm.median()),
                           "v1_nearest_same_level_expert_mean_mm": float(PR.v1_nearest_same_level_expert_mm.mean()),
                           "v2_nearest_same_level_expert_mean_mm": float(PR.v2_nearest_same_level_expert_mm.mean()),
                           "gcz_atlas_choice_reproduces_a06": bool(atlas_match),
                           "v1_to_gcz_atlas_transfer_mean_mm": float(PR.filter(like="v1_to_gcz_atlas").stack().mean()),
                           "v2_to_gcz_atlas_transfer_mean_mm": float(PR.filter(like="v2_to_gcz_atlas").stack().mean())},
            "clinical_verification": "not obtained for any of the 29 points",
            "points_requiring_physician_confirmation": Q.CandidateID.tolist() + ["L1-X06", "L1-X09"]}
    write_json(O / "summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("points_requiring_physician_confirmation",)}, indent=1, default=str))
    ok = (pkg["ids_unique"] and pkg["ids_in_v1"] and pkg["labels_equal_v1"] and pkg["all69_frozen_columns_equal_v1_mm"] == 0 and pkg["all69_unchanged_equal_v1_mm"] == 0
          and summ["v1_copy_sha256"] == v1_sha)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
