"""A07 - Scoring of the external predictions against the frozen reference locations.

The analysis plan (protocol.json) is written before any metric is computed and is not changed
afterwards.  The reference file must have the hash recorded when it was frozen (a03).
"""
from __future__ import annotations

import datetime as dt
import json

import joblib
import numpy as np
import pandas as pd

from common import BASE, FINAL, MS_DIR, LEVELS, LIGAMENTS, OUT, out_dir, sha256, write_json
from extmetrics import case_metrics, summarize

import gcz  # noqa: E402

O = out_dir("a07_score")
A03, A06 = OUT / "a03_reference", OUT / "a06_predict"
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL"]
FOLDS = ["fold_held_S01", "fold_held_S02", "fold_held_S03"]
REF_CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
PROTOCOL = {
    "written_before_scoring": True,
    "primary_metric": "Hungarian-matched mean distance (mm) within vertebra and class, macro over classes (paper convention), "
                      "raw manually specified endpoint locations, provisional (unconfirmed) classes, reported for each of the three folds",
    "label_free_co_primary": "mean distance from each reference point to the nearest prediction of any class (R->P, all classes pooled per vertebra)",
    "secondary": ["median, RMSE, max of matched distances", "Pass@2/3/5 mm (case-averaged and pooled)",
                  "matched reference coverage", "reference points within 2/3/5 mm of a prediction",
                  "predictions within 2/3/5 mm of a reference point", "P->R and symmetric distance",
                  "per-class and per-level results", "paired differences GCZ-RL minus GCZ per vertebra-class case",
                  "region feasibility (reference landmark inside the calibrated zone, definition of revision_analyses.compactness)"],
    "comparators": ["GCZ", "GCZ + projection (geometry-only, revision_analyses ablation stage)", "GCZ-RL"],
    "sensitivity": ["closest outer-surface point of each reference location instead of the raw location",
                    "class-agnostic matching (all classes pooled per vertebra)",
                    "exclusion of the reference locations within 0.03 of a rule boundary of the class assignment",
                    "all three frozen folds reported; mean and range are descriptive (folds are not independent samples)"],
    "not_done": ["significance tests or confidence intervals: one specimen, five correlated vertebrae",
                 "any selection of fold, seed, frame or reference variant by external performance"],
    "classes_without_reference": "CL (no spring at the facet joints): reported as NA",
}


def ref_sets(ref, coords, subset):
    r = ref if subset == "all" else ref[ref.rule_margin >= 0.03]
    by_case = {}
    for (lv, lab), g in r.groupby(["Vertebra", "ProposedLigament"]):
        by_case.setdefault(lv, {})[lab] = (g[coords].to_numpy(float), g.LocationID.tolist())
    return by_case


def main():
    freeze = json.loads((A03 / "freeze.json").read_text())
    assert sha256(A03 / "reference_frozen.csv") == freeze["reference_frozen_sha256"], "reference changed after freezing"
    proto_path = O / "protocol.json"
    if not proto_path.exists():
        write_json(proto_path, {**PROTOCOL, "written_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                "predictions_sha256": sha256(A06 / "predictions.csv"),
                                "reference_sha256": freeze["reference_frozen_sha256"]})
    ref = pd.read_csv(A03 / "reference_frozen.csv")
    pr = pd.read_csv(A06 / "predictions.csv")
    P = {}
    for (fold, m, lv, lig), g in pr.groupby(["fold", "method", "level", "ligament"]):
        P.setdefault((fold, m, lv), {})[lig] = g.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    variants = {"raw": ["X_mm", "Y_mm", "Z_mm"], "surface": ["Xs_mm", "Ys_mm", "Zs_mm"]}
    cases_, pairs_, points_ = [], [], []
    for var, coords in variants.items():
        for subset in ("all", "excl_boundary"):
            R = ref_sets(ref, coords, subset)
            for fold in FOLDS:
                for m in METHODS:
                    for lv in LEVELS:
                        pred = P.get((fold, m, lv), {})
                        # class-specific
                        for lig in REF_CLASSES:
                            g = R.get(lv, {}).get(lig)
                            if g is None:
                                continue
                            met, det = case_metrics(pred.get(lig), g[0])
                            row = {"variant": var, "subset": subset, "mode": "class", "fold": fold, "method": m, "level": lv, "ligament": lig, **met}
                            cases_.append(row)
                            if det and var == "raw" and subset == "all":
                                for a, b, d in det["pairs"]:
                                    pairs_.append({"fold": fold, "method": m, "level": lv, "ligament": lig, "LocationID": g[1][b],
                                                   "pred_index": a, "distance_mm": d})
                                for j, loc_id in enumerate(g[1]):
                                    points_.append({"variant": var, "mode": "class", "fold": fold, "method": m, "level": lv,
                                                    "ligament": lig, "LocationID": loc_id, "nearest_pred_mm": float(det["r2p"][j])})
                        # class-agnostic
                        allg = [(x[0], x[1], lab) for lab, x in R.get(lv, {}).items()]
                        if not allg:
                            continue
                        G = np.vstack([a for a, _, _ in allg])
                        ids = sum([b for _, b, _ in allg], [])
                        labs = sum([[lab] * len(b) for _, b, lab in allg], [])
                        PP = [x for x in pred.values() if x is not None and len(x)]
                        met, det = case_metrics(np.vstack(PP) if PP else None, G)
                        cases_.append({"variant": var, "subset": subset, "mode": "agnostic", "fold": fold, "method": m, "level": lv,
                                       "ligament": "all classes", **met})
                        if det and subset == "all":
                            for j, loc_id in enumerate(ids):
                                points_.append({"variant": var, "mode": "agnostic", "fold": fold, "method": m, "level": lv,
                                                "ligament": labs[j], "LocationID": loc_id, "nearest_pred_mm": float(det["r2p"][j])})
    C = pd.DataFrame(cases_)
    C.to_csv(O / "case_metrics.csv", index=False)
    pd.DataFrame(pairs_).to_csv(O / "matched_pairs.csv", index=False)
    pd.DataFrame(points_).to_csv(O / "reference_point_distances.csv", index=False)
    # summaries
    S = []
    for (var, subset, mode, fold, m), g in C.groupby(["variant", "subset", "mode", "fold", "method"]):
        s = summarize(g, REF_CLASSES if mode == "class" else ["all classes"])
        pooled = pd.DataFrame(pairs_)
        if var == "raw" and subset == "all" and mode == "class":
            e = pooled[(pooled.fold == fold) & (pooled.method == m)].distance_mm
            s.update({"pooled_median_mm": float(e.median()), "pooled_rmse_mm": float(np.sqrt((e ** 2).mean())),
                      "pooled_p90_mm": float(e.quantile(0.9)), "pooled_p95_mm": float(e.quantile(0.95)),
                      "pooled_max_mm": float(e.max()), "pooled_iqr_mm": float(e.quantile(0.75) - e.quantile(0.25))})
        S.append({"variant": var, "subset": subset, "mode": mode, "fold": fold, "method": m,
                  **{k: v for k, v in s.items() if not isinstance(v, dict)},
                  **{f"mae_{k}": v for k, v in s.get("per_class_mae_mm", {}).items()}})
    S = pd.DataFrame(S)
    S.to_csv(O / "summary_by_fold.csv", index=False)
    num = [c for c in S.columns if S[c].dtype.kind in "fi"]
    A = S.groupby(["variant", "subset", "mode", "method"])[num].agg(["mean", "min", "max"])
    A.columns = [f"{a}__{b}" for a, b in A.columns]
    A.reset_index().to_csv(O / "summary_across_folds.csv", index=False)
    # per class and per level (primary variant)
    prim = C[(C.variant == "raw") & (C.subset == "all")]
    cl = prim[prim["mode"] == "class"]
    pc = cl.groupby(["fold", "method", "ligament"]).agg(cases=("level", "size"), n_ref=("n_ref", "sum"), n_pred=("n_pred", "sum"),
                                                         n_matched=("n_matched", "sum"), mae_mm=("mae_mm", "mean"),
                                                         r2p_mean_mm=("r2p_mean_mm", "mean"), pass5_pct=("pass5_pct", "mean"),
                                                         ref_within_5mm_pct=("ref_within_5mm_pct", "mean")).reset_index()
    pc.to_csv(O / "per_class.csv", index=False)
    pl = []
    for (fold, m, lv), g in cl.groupby(["fold", "method", "level"]):
        s = summarize(g, REF_CLASSES)
        pl.append({"fold": fold, "method": m, "level": lv, "classes": int(g.ligament.nunique()), "n_ref": s["n_ref"],
                   "macro_mae_mm": s.get("macro_mae_mm"), "r2p_mean_mm": s.get("r2p_mean_mm"),
                   "pass5_case_avg_pct": s.get("pass5_case_avg_pct"), "ref_within_5mm_pct": s.get("ref_within_5mm_pct")})
    pd.DataFrame(pl).to_csv(O / "per_level.csv", index=False)
    # paired differences per vertebra-class case
    key = ["variant", "subset", "mode", "fold", "level", "ligament"]
    piv = C.pivot_table(index=key, columns="method", values=["mae_mm", "r2p_mean_mm"]).reset_index()
    piv.columns = ["__".join([c for c in col if c]) for col in piv.columns]
    for metric in ("mae_mm", "r2p_mean_mm"):
        piv[f"delta_{metric}_RL_minus_GCZ"] = piv[f"{metric}__GCZ-RL"] - piv[f"{metric}__GCZ"]
        piv[f"delta_{metric}_proj_minus_GCZ"] = piv[f"{metric}__GCZ + projection"] - piv[f"{metric}__GCZ"]
        piv[f"delta_{metric}_RL_minus_proj"] = piv[f"{metric}__GCZ-RL"] - piv[f"{metric}__GCZ + projection"]
    piv.to_csv(O / "paired_differences.csv", index=False)
    cnt = []
    for (var, subset, mode, fold), g in piv.groupby(["variant", "subset", "mode", "fold"]):
        for metric in ("mae_mm", "r2p_mean_mm"):
            d = g[f"delta_{metric}_RL_minus_GCZ"].dropna()
            cnt.append({"variant": var, "subset": subset, "mode": mode, "fold": fold, "metric": metric, "cases": len(d),
                        "improved": int((d < -0.01).sum()), "unchanged": int((d.abs() <= 0.01).sum()), "worse": int((d > 0.01).sum()),
                        "mean_delta_mm": float(d.mean()), "median_delta_mm": float(d.median())})
    pd.DataFrame(cnt).to_csv(O / "paired_counts.csv", index=False)
    # region feasibility (definition of revision_analyses.compactness)
    import trimesh
    from scipy.spatial import cKDTree
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    Rm, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    feas = []
    for fold in FOLDS:
        thr = joblib.load(BASE / "part2_patient_loso_14" / "outputs" / "models" / f"{fold}_extra_trees.joblib")["thresholds"]
        for lv in LEVELS:
            v = np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) @ Rm.T + t
            kd = cKDTree(v)
            for lig in REF_CLASSES:
                g = ref[(ref.Vertebra == lv) & (ref.ProposedLigament == lig)]
                if g.empty:
                    continue
                for zone_kind, third in (("selection", True), ("projection", False)):
                    zset = {tuple(x) for x in gcz.candidate_vertices(v, lig, thr, third_fallback=third)}
                    mask = np.fromiter((tuple(x) in zset for x in v), bool, len(v))
                    for coords, var in ((["X_mm", "Y_mm", "Z_mm"], "raw"), (["Xs_mm", "Ys_mm", "Zs_mm"], "surface")):
                        inside = mask[kd.query(g[coords].to_numpy(float))[1]]
                        feas.append({"fold": fold, "level": lv, "ligament": lig, "zone": zone_kind, "variant": var, "n_ref": len(g),
                                     "n_inside": int(inside.sum()), "zone_vertex_fraction_pct": 100 * mask.mean()})
    pd.DataFrame(feas).to_csv(O / "region_feasibility.csv", index=False)
    head = S[(S.variant == "raw") & (S.subset == "all")][["mode", "fold", "method", "macro_mae_mm", "r2p_mean_mm", "pass5_case_avg_pct",
                                                           "ref_within_5mm_pct", "symmetric_mm", "n_ref", "n_matched"]]
    print(head.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
