"""C28 - Why GCZ-RL predictions are almost identical to GCZ on the Experimental Dataset (diagnosis; nothing is refitted, no model,
threshold, or reference coordinate is changed).

The residual stage of GCZ-RL is replayed with the archived fold bundles (models, blend weights, correction radii, thresholds,
benchmark prior) on the stored GCZ points, and every intermediate quantity is logged:

  features x -> Extra Trees residual dp -> clip to the correction radius -> corrected point gp + dp -> projection 1 onto the class zone
  -> blend gp + alpha (corr - gp) -> projection 2 onto the class zone = GCZ-RL point

The replay must reproduce the stored GCZ-RL predictions exactly (Experimental: a06; Expert-Annotated held-out folds: run_part2), so the
logged values are the ones behind the published results. The same quantities are computed for the held-out Expert-Annotated vertebrae of
each fold (where GCZ-RL improves on GCZ) for comparison. Analyses:
  1 stages      size of the correction at every stage; share removed by alpha = 0, the clip, and each projection
  2 targets     the residual each reference would require (Hungarian pairing of training, gczrl.residuals) against the predicted one
  3 features    feature values of the Experimental points against the training distribution of the fold (z scores, share outside the
                training range), with the Extra Trees feature importances
  4 frames      frame transform, axis directions and handedness, vertebra size and mesh resolution, zone reachability of the reference
  5 matching    how many predicted points enter the Hungarian score, and how many of the changed points do
  6 subsets     GCZ and GCZ-RL on the QC subsets of the Experimental reference (c11: consistent / questionable / inconsistent with the
                expert convention; defined from the anatomy and the expert data, without any prediction), metric of c02
Writes outputs/c28_gczrl_correction_diagnosis/.
"""
from __future__ import annotations

import json
import pickle

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from common import BASE, FINAL, LEVELS, LIGAMENTS, OUT, out_dir, write_json
import cases  # noqa: E402
import gczrl  # noqa: E402
from data_io import SOURCE_ID  # noqa: E402
import a06_predict as a6  # noqa: E402  (external_vertices; the same frame and surfaces as the published run)
import c02_score_all as c2  # noqa: E402

import sys  # noqa: E402
# default: the reported run (a06, one entry per surface point); --earlier: the earlier run with repeated vertices (archived a06 outputs)
EARLIER = "--earlier" in sys.argv
O = out_dir("c28_gczrl_correction_diagnosis" + ("/earlier_triangle_soup" if EARLIER else ""))
PRED = OUT / ("a06_predict_triangle_soup_20261129" if EARLIER else "a06_predict") / "predictions.csv"
P2 = BASE / "part2_patient_loso_14"
FOLDS = json.loads((P2 / "outputs" / "fold_details.json").read_text())
COHORT = {"S01": ["L1", "L2", "L3", "L4", "L5"], "S02": ["L1", "L2", "L3", "L4"], "S03": ["L1", "L2", "L3", "L4", "L5"]}
gczrl.SIDE_LOCKED = {"ITL", "CL"}
FEATS = (["c_x", "c_y", "c_z", "c_abs_lateral", "c_y_dup", "c_z_dup", "d_zone_centroid_mm", "d_zone_boundary_mm", "rel_y",
          "zone_c_x", "zone_c_y", "zone_c_z", "zone_spread_x", "zone_spread_y", "zone_spread_z", "zone_vertex_count",
          "zone_pca1", "zone_pca2", "zone_pca3", "level"] + [f"class_{l}" for l in LIGAMENTS]
         + ["normal_x", "normal_y", "normal_z", "curvature", "signed_lateral", "d_prior_mm", "dir_prior_x", "dir_prior_y", "dir_prior_z"])
EPS = 1e-6


def replay(ctx, model, radius, alpha, key, verts, gp, lig):
    gp = np.atleast_2d(gp).astype(float)
    X = np.array([gczrl.point_features(ctx, verts, p, lig, key[1], key=key) for p in gp])
    dp = np.asarray(model.predict(X), float)
    dpc = np.array([gczrl.clip(d, radius) for d in dp])
    corr = gczrl.project_to_zone(ctx, verts, gp + dpc, lig, ref=gp)
    bl = gp + alpha * (corr - gp)
    final = gczrl.project_to_zone(ctx, verts, bl, lig, ref=gp)
    return X, dp, dpc, corr, bl, final


def cos(a, b):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    out = np.full(len(a), np.nan)
    ok = (na > EPS) & (nb > EPS)
    out[ok] = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
    return out


def spacing(v):
    return float(np.median(cKDTree(v).query(v, k=2)[0][:, 1]))


def run():
    ext, frame = a6.external_vertices_triangle_soup() if EARLIER else a6.external_vertices()
    a06 = pd.read_csv(PRED)
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    ea_rl = pd.read_csv(P2 / "outputs" / "predictions_gczrl.csv")
    rows, feat_rows, train_feats, zone_rows, imp = [], [], {}, [], {}
    uniq = {lv: len(np.unique(ext[lv][0], axis=0)) for lv in LEVELS}
    for fold in FOLDS:
        tag = fold["fold"]
        b = joblib.load(P2 / "outputs" / "models" / f"{tag}_extra_trees.joblib")
        geo = pickle.loads((P2 / "checkpoints" / f"{tag}_gcz.pkl").read_bytes())
        ctx = gczrl.Context(thresholds=b["thresholds"], bench_norm=b["benchmark_prior"])
        train_keys = [(SOURCE_ID[s], lv) for s in fold["training_subjects"] for lv in COHORT[s]]
        test_keys = [(SOURCE_ID[fold["held_out_subject"]], lv) for lv in COHORT[fold["held_out_subject"]]]
        # training features of the fold (the samples the residual models were fitted on)
        X, Y, meta = gczrl.training_samples(ctx, train_keys, lambda k: cases.mesh(*k, "vtk"), lambda k: geo["train_gcz"].get(k),
                                            lambda k: cases.landmarks(*k))
        train_feats[tag] = (X, Y, meta)
        for name, m in b["models"].items():
            imp[(tag, name)] = m.feature_importances_
        jobs = [("Experimental", ("ANSYS", lv), ext[lv][0], {l: a06[(a06.fold == tag) & (a06.method == "GCZ") & (a06.level == lv) & (a06.ligament == l)]
                                                               .sort_values("point_index")[["x", "y", "z"]].to_numpy(float) for l in LIGAMENTS},
                 {l: ref[(ref.Vertebra == lv) & (ref.ProposedLigament == l)][["X_mm", "Y_mm", "Z_mm"]].to_numpy(float) for l in LIGAMENTS},
                 lambda lv, l: a06[(a06.fold == tag) & (a06.method == "GCZ-RL") & (a06.level == lv) & (a06.ligament == l)]
                 .sort_values("point_index")[["x", "y", "z"]].to_numpy(float)) for lv in LEVELS]
        jobs += [("Expert-Annotated", k, cases.mesh(*k, "vtk"), geo["test_gcz"][k] or {}, cases.landmarks(*k) or {},
                  lambda lv, l, k=k: ea_rl[(ea_rl.patient == k[0]) & (ea_rl.level == lv) & (ea_rl.ligament == l)]
                  .sort_values("point_index")[["x", "y", "z"]].to_numpy(float)) for k in test_keys]
        for ds, key, verts, base, gt, stored in jobs:
            lv = key[1]
            sp = spacing(np.unique(verts, axis=0))
            ctx.kd_cache.clear()
            for lig in LIGAMENTS:
                gp = base.get(lig)
                if gp is None or not len(gp):
                    continue
                gp = np.atleast_2d(gp).astype(float)
                name, alpha = b["selection"][lig][0], float(b["selection"][lig][1])
                Xp, dp, dpc, corr, bl, final = replay(ctx, b["models"][name], b["correction_radius_mm"][lig], alpha, key, verts, gp, lig)
                st = stored(lv, lig)
                assert st.shape == final.shape and np.abs(st - final).max() < 1e-6, (ds, tag, lv, lig, np.abs(st - final).max())
                zone = ctx.zone(verts, lig)
                zu = np.unique(zone, axis=0)
                zsp = spacing(zu) if len(zu) > 2 else np.nan
                g = np.atleast_2d(gt.get(lig)) if gt.get(lig) is not None and len(gt.get(lig)) else None
                tgt = gczrl.residuals(gp, g) if g is not None else np.full_like(gp, np.nan)
                paired = np.zeros(len(gp), bool)
                if g is not None:
                    paired[linear_sum_assignment(np.linalg.norm(gp[:, None] - g[None], axis=2))[0]] = True
                if g is not None:
                    dz = cKDTree(zone).query(g)[0] if len(zone) > 1 else np.full(len(g), np.nan)
                    for j, d in enumerate(dz):
                        zone_rows.append({"dataset": ds, "fold": tag, "level": lv, "ligament": lig, "ref_index": j, "ref_to_zone_mm": float(d)})
                c_dp_tgt = cos(dpc, tgt)
                for i in range(len(gp)):
                    rows.append({"dataset": ds, "fold": tag, "level": lv, "ligament": lig, "point": i, "alpha": alpha, "model": name,
                                 "radius_mm": b["correction_radius_mm"][lig], "dp_mm": float(np.linalg.norm(dp[i])),
                                 "clipped": bool(np.linalg.norm(dp[i]) > b["correction_radius_mm"][lig]), "dpc_mm": float(np.linalg.norm(dpc[i])),
                                 "after_proj1_mm": float(np.linalg.norm(corr[i] - gp[i])), "after_blend_mm": float(np.linalg.norm(bl[i] - gp[i])),
                                 "final_mm": float(np.linalg.norm(final[i] - gp[i])), "mesh_spacing_mm": sp, "zone_spacing_mm": zsp, "zone_vertices": len(zone), "zone_unique_vertices": len(zu),
                                 "cos_proj1_vs_dpc": float(cos((corr[i] - gp[i])[None], dpc[i][None])[0]),
                                 "paired": bool(paired[i]), "target_mm": float(np.linalg.norm(tgt[i])), "cos_dpc_target": float(c_dp_tgt[i]),
                                 "dpc_x": dpc[i][0], "dpc_y": dpc[i][1], "dpc_z": dpc[i][2], "tgt_x": tgt[i][0], "tgt_y": tgt[i][1], "tgt_z": tgt[i][2],
                                 "gp_x": gp[i][0], "gp_y": gp[i][1], "gp_z": gp[i][2], "fin_x": final[i][0], "fin_y": final[i][1], "fin_z": final[i][2]})
                    feat_rows.append({"dataset": ds, "fold": tag, "level": lv, "ligament": lig, "point": i, **dict(zip(FEATS, Xp[i]))})
            print(ds, tag, lv, "replayed", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(feat_rows), train_feats, pd.DataFrame(zone_rows), imp, frame, ext


def stage_summary(R):
    out = []
    for ds, g in R.groupby("dataset"):
        a0 = g.alpha == 0
        act = g[~a0]
        out.append({"dataset": ds, "points": len(g), "classes_x_folds_alpha0": int(g[a0].groupby(["fold", "ligament"]).ngroups),
                    "points_alpha0_pct": a0.mean() * 100, "dp_median_mm": g.dp_mm.median(), "dp_p90_mm": g.dp_mm.quantile(.9),
                    "clipped_pct": g.clipped.mean() * 100, "paired_points": int(g.paired.sum()), "paired_pct": g.paired.mean() * 100,
                    "target_median_paired_mm": g[g.paired].target_mm.median(),
                    "dpc_over_target_median_paired": float((g[g.paired].dpc_mm / g[g.paired].target_mm.replace(0, np.nan)).median()),
                    "proj1_snapback_pct_alpha_pos": (act.after_proj1_mm < EPS).mean() * 100,
                    "proj1_retained_median_alpha_pos": float((act.after_proj1_mm / act.dpc_mm.replace(0, np.nan)).median()),
                    "cos_proj1_vs_dpc_median": act.cos_proj1_vs_dpc.median(),
                    "final_unchanged_pct": (g.final_mm < EPS).mean() * 100, "final_unchanged_alpha_pos_pct": (act.final_mm < EPS).mean() * 100,
                    "final_median_mm": g.final_mm.median(), "final_mean_mm": g.final_mm.mean(), "final_p90_mm": g.final_mm.quantile(.9),
                    "zone_spacing_median_mm": g.zone_spacing_mm.median(), "mesh_spacing_median_mm": g.mesh_spacing_mm.median(),
                    "dpc_below_half_zone_spacing_pct": (g.dpc_mm < 0.5 * g.zone_spacing_mm).mean() * 100,
                    "cos_dpc_target_median_paired": g[g.paired].cos_dpc_target.median(),
                    "cos_dpc_target_pos_pct_paired": (g[g.paired].cos_dpc_target.dropna() > 0).mean() * 100,
                    "final_changed_paired_pct": (g[g.paired].final_mm > EPS).mean() * 100})
    return pd.DataFrame(out)


def target_by_class(R):
    out = []
    for (ds, lig), g in R[R.paired].groupby(["dataset", "ligament"]):
        D = g[["dpc_x", "dpc_y", "dpc_z"]].to_numpy()
        T = g[["tgt_x", "tgt_y", "tgt_z"]].to_numpy()
        ok = np.isfinite(T).all(1)
        frac = 1 - ((T[ok] - D[ok]) ** 2).sum() / (T[ok] ** 2).sum()     # share of the squared target removed by the predicted residual
        out.append({"dataset": ds, "ligament": lig, "points": len(g), "target_median_mm": g.target_mm.median(), "dpc_median_mm": g.dpc_mm.median(),
                    "final_median_mm": g.final_mm.median(), "cos_dpc_target_median": g.cos_dpc_target.median(),
                    "target_energy_removed_by_dpc_pct": frac * 100, "alpha_values": ",".join(sorted({f"{a:g}" for a in g.alpha}))})
    return pd.DataFrame(out)


def feature_shift(F, train_feats, imp):
    out = []
    for f in FEATS:
        if f.startswith("class_"):
            continue
        k = FEATS.index(f)
        z_exp, z_ea, out_exp, out_ea = [], [], [], []
        for tag, (X, _, meta) in train_feats.items():
            orig = np.array([not m[3] for m in meta])
            x = X[orig, k]
            mu, sd, lo, hi = x.mean(), x.std() + 1e-12, x.min(), x.max()
            for ds, zl, ol in (("Experimental", z_exp, out_exp), ("Expert-Annotated", z_ea, out_ea)):
                v = F[(F.dataset == ds) & (F.fold == tag)][f].to_numpy()
                zl.extend((v - mu) / sd)
                ol.extend((v < lo) | (v > hi))
        imps = [v[k] for v in imp.values()]
        out.append({"feature": f, "importance_mean": float(np.mean(imps)), "z_median_experimental": float(np.median(z_exp)),
                    "abs_z_median_experimental": float(np.median(np.abs(z_exp))), "outside_training_range_experimental_pct": float(np.mean(out_exp) * 100),
                    "abs_z_median_expert_annotated_heldout": float(np.median(np.abs(z_ea))),
                    "outside_training_range_expert_annotated_heldout_pct": float(np.mean(out_ea) * 100)})
    return pd.DataFrame(out).sort_values("importance_mean", ascending=False)


def matching(R, ref):
    """Share of predicted points that enter the Hungarian score, and of the changed points that do (GCZ-RL, per fold)."""
    out = []
    for (ds, tag, lv, lig), g in R[R.dataset == "Experimental"].groupby(["dataset", "fold", "level", "ligament"]):
        G = ref[(ref.Vertebra == lv) & (ref.ProposedLigament == lig)][["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
        if not len(G):
            continue
        P = g[["fin_x", "fin_y", "fin_z"]].to_numpy()
        d = np.linalg.norm(P[:, None] - G[None], axis=2)
        r, _ = linear_sum_assignment(d)
        changed = g.final_mm.to_numpy() > EPS
        out.append({"dataset": ds, "fold": tag, "level": lv, "ligament": lig, "n_pred": len(P), "n_ref": len(G), "n_matched": len(r),
                    "n_changed": int(changed.sum()), "n_changed_matched": int(changed[r].sum())})
    return pd.DataFrame(out)


def matching_ea(R):
    out = []
    for (tag, lv, lig), g in R[R.dataset == "Expert-Annotated"].groupby(["fold", "level", "ligament"]):
        fold = next(f for f in FOLDS if f["fold"] == tag)
        G = (cases.landmarks(SOURCE_ID[fold["held_out_subject"]], lv) or {}).get(lig)
        if G is None or not len(G):
            continue
        G = np.atleast_2d(G)
        P = g[["fin_x", "fin_y", "fin_z"]].to_numpy()
        d = np.linalg.norm(P[:, None] - G[None], axis=2)
        r, _ = linear_sum_assignment(d)
        changed = g.final_mm.to_numpy() > EPS
        out.append({"dataset": "Expert-Annotated", "fold": tag, "level": lv, "ligament": lig, "n_pred": len(P), "n_ref": len(G), "n_matched": len(r),
                    "n_changed": int(changed.sum()), "n_changed_matched": int(changed[r].sum())})
    return pd.DataFrame(out)


def frames(frame, ext, train_feats):
    e = pd.read_csv(OUT / "c03_label_audit" / "expert_points_training.csv")
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv").fillna({"Part": "", "Side": ""})
    side = ref.Side.where(ref.ProposedLigament != "ITL", ref.Part)               # v1 stores the ITL side in Part
    mid = {lv: ext[lv][0][:, 0].mean() for lv in LEVELS}
    ref_dx = ref.X_mm - ref.Vertebra.map(mid)
    span_exp = np.array([np.ptp(ext[lv][0], axis=0) for lv in LEVELS])
    keys = sorted({(SOURCE_ID[s], lv) for s in COHORT for lv in COHORT[s]})
    span_tr = np.array([np.ptp(cases.mesh(*k, "vtk"), axis=0) for k in keys])
    nv_tr = [len(cases.mesh(*k, "vtk")) for k in keys]
    sp_tr = [spacing(cases.mesh(*k, "vtk")) for k in keys]
    res = {"frame_rotation": frame["rotation"], "frame_translation_mm": frame["translation_mm"],
           "frame_is_identity": bool(np.allclose(frame["rotation"], np.eye(3)) and np.allclose(frame["translation_mm"], 0)),
           "left_minus_right_mean_x_mm": {"expert_annotated": float(e[e.side == "L"].x_minus_mid_mm.mean() - e[e.side == "R"].x_minus_mid_mm.mean()),
                                          "experimental_reference": float(ref_dx[side == "L"].mean() - ref_dx[side == "R"].mean())},
           "vertebra_span_mm_experimental_mean": span_exp.mean(0).round(1).tolist(), "vertebra_span_mm_training_mean": span_tr.mean(0).round(1).tolist(),
           "vertebra_span_mm_training_range": [span_tr.min(0).round(1).tolist(), span_tr.max(0).round(1).tolist()],
           "mesh_vertices_experimental_entries": [len(ext[lv][0]) for lv in LEVELS], "mesh_vertices_experimental_unique": [len(np.unique(ext[lv][0], axis=0)) for lv in LEVELS], "mesh_vertices_training_range": [min(nv_tr), max(nv_tr)],
           "mesh_spacing_mm_experimental_unique": [round(spacing(np.unique(ext[lv][0], axis=0)), 3) for lv in LEVELS],
           "mesh_spacing_mm_training_range": [round(min(sp_tr), 3), round(max(sp_tr), 3)]}
    # superior and posterior directions within each vertebra (AABB-normalized coordinates of every point in its own vertebra):
    # parts S above parts I, SSL posterior of ALL and PLL, in both datasets
    e2 = e.assign(part=e.part.fillna(""))
    res["axes_expert_annotated"] = {"S_minus_I_z_n": float(e2[e2.part == "S"].z_n.mean() - e2[e2.part == "I"].z_n.mean()),
                                    "SSL_minus_ALL_y_n": float(e2[e2.ligament == "SSL"].y_n.mean() - e2[e2.ligament == "ALL"].y_n.mean())}
    res["axes_experimental_reference"] = {"S_minus_I_z_n": float(ref[ref.Part == "S"].z_n.mean() - ref[ref.Part == "I"].z_n.mean()),
                                          "SSL_minus_ALL_y_n": float(ref[ref.ProposedLigament == "SSL"].y_n.mean() - ref[ref.ProposedLigament == "ALL"].y_n.mean())}
    return res


def subsets(pred):
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    qc = pd.read_csv(OUT / "c11_anatomical_qc" / "anatomical_qc_table.csv")[["CandidateID", "QC_status"]]
    ref = ref.merge(qc, on="CandidateID", how="left", validate="1:1")
    assert ref.QC_status.notna().all()
    P = c2.load(pred, ["GCZ", "GCZ-RL"])
    sets = {"all (69)": ref, "consistent": ref[ref.QC_status == "consistent"],
            "consistent + questionable": ref[ref.QC_status != "inconsistent with expert convention"],
            "inconsistent with expert convention": ref[ref.QC_status == "inconsistent with expert convention"]}
    rows, cases_ = [], []
    for name, r in sets.items():
        C, D = c2.case_table(P, c2.gt_of(r), name)
        S = c2.summary_rows(C, D, c2.CLASSES)
        m = C[~C.missing_prediction].groupby(["method", "level", "ligament"]).mae_mm.mean().unstack(0).dropna()
        diff = m["GCZ-RL"] - m["GCZ"]
        for meth in ["GCZ", "GCZ-RL"]:
            g = S[S.method == meth]
            rows.append({"subset": name, "method": meth, "points": len(r), "classes": r.ProposedLigament.nunique(),
                         "vertebra_class_cases": int(g.cases.iloc[0]), "macro_mae_mm_mean": g.macro_mae_mm.mean(), "macro_mae_mm_sd": g.macro_mae_mm.std(),
                         "pairs_mean_mm": g.pairs_mean_mm.mean(), "pass2_pct": g.pass2_pct.mean(), "pass5_pct": g.pass5_pct.mean(),
                         "cases_gczrl_better": int((diff < -EPS).sum()), "cases_gczrl_worse": int((diff > EPS).sum()), "cases_equal": int((diff.abs() <= EPS).sum())})
        per = C[~C.missing_prediction].groupby(["method", "ligament"]).mae_mm.mean().unstack(0)
        per["subset"] = name
        cases_.append(per.reset_index())
    return pd.DataFrame(rows), pd.concat(cases_), ref.groupby(["QC_status", "ProposedLigament"]).size().unstack(fill_value=0)


def main():
    R, F, train_feats, Z, imp, frame, ext = run()
    R.to_csv(O / "points_stages.csv", index=False)
    F.to_csv(O / "point_features.csv", index=False)
    S = stage_summary(R)
    S.to_csv(O / "stage_summary.csv", index=False)
    T = target_by_class(R)
    T.to_csv(O / "target_vs_predicted_by_class.csv", index=False)
    FS = feature_shift(F, train_feats, imp)
    FS.to_csv(O / "feature_shift.csv", index=False)
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    M = pd.concat([matching(R, ref), matching_ea(R)], ignore_index=True)
    M.to_csv(O / "matching.csv", index=False)
    Zs = Z.groupby("dataset").ref_to_zone_mm.agg(median="median", p90=lambda x: x.quantile(.9), within_1mm_pct=lambda x: (x <= 1).mean() * 100,
                                                  mean="mean")
    Zs.to_csv(O / "reference_to_zone.csv")
    Zc = Z.groupby(["dataset", "ligament"]).ref_to_zone_mm.median().unstack(0)
    Zc.to_csv(O / "reference_to_zone_by_class.csv")
    FR = frames(frame, ext, train_feats)
    SB, SBc, SBn = subsets(PRED)
    SB.to_csv(O / "qc_subsets.csv", index=False)
    SBc.to_csv(O / "qc_subsets_by_class.csv", index=False)
    SBn.to_csv(O / "qc_subset_counts.csv")
    mm = M.groupby("dataset")[["n_pred", "n_ref", "n_matched", "n_changed", "n_changed_matched"]].sum()
    summ = {"replay_reproduces_stored_predictions": "yes, maximum deviation < 1e-6 mm for every fold, vertebra, and class (assertion)",
            "stages": S.set_index("dataset").to_dict("index"), "frames": FR,
            "matching": {ds: {"pred_points": int(r.n_pred), "ref_points": int(r.n_ref), "matched_pct_of_pred": float(r.n_matched / r.n_pred * 100),
                              "changed_points": int(r.n_changed), "changed_points_matched_pct": float(r.n_changed_matched / max(r.n_changed, 1) * 100)}
                         for ds, r in mm.iterrows()},
            "reference_to_zone_mm": Zs.to_dict("index"),
            "top_features": FS.head(8)[["feature", "importance_mean", "abs_z_median_experimental", "outside_training_range_experimental_pct",
                                        "abs_z_median_expert_annotated_heldout", "outside_training_range_expert_annotated_heldout_pct"]].to_dict("records")}
    write_json(O / "summary.json", summ)
    pd.set_option("display.width", 250)
    print(S.T.to_string())
    print(T.round(2).to_string(index=False))
    print(FS.round(3).head(14).to_string(index=False))
    print(mm)
    print(Zs.round(2))
    print(Zc.round(2))
    print(json.dumps(FR, indent=1))
    print(SB.round(3).to_string(index=False))
    print(SBn)


if __name__ == "__main__":
    main()
