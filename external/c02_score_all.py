"""C02 - Experimental Dataset: GCZ, GCZ + projection, GCZ-RL (frozen fold models, a06) and SLD (c01) scored against the
69 candidate landmarks with the metric code of the Expert-Annotated Dataset evaluation (code/ligament/metrics.py:
evaluate, summarize; the code behind Table 5), so that both datasets use identical definitions:

  MAE    Hungarian-matched distance within vertebra and class; mean over the vertebrae of a class; macro over classes
  Pass@d share of matched pairs within d mm per vertebra-class case; mean over the vertebrae of a class; macro over
         classes (d = 2, 3, 5) -- the convention of Table 5 ("averaged over vertebra-class cases")

plus the coverage measures of metrics.pair_metrics (R->P, P->R, candidates within 5 mm), per vertebra, paired
comparisons (GCZ-RL vs GCZ, GCZ-RL vs SLD) and the subsets of the sensitivity analysis. GCZ and GCZ-RL have one result
per fold; SLD has no training step and one result. Predictions are read from the stored coordinates only.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, sha256, write_json
from metrics import evaluate, summarize  # noqa: E402  (repository metric code)

O = out_dir("c02_score")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL", "SLD"]


def load(path, method_filter=None):
    pr = pd.read_csv(path)
    P = {}
    for (fold, m, lv, lig), g in pr.groupby(["fold", "method", "level", "ligament"]):
        if method_filter and m not in method_filter:
            continue
        P.setdefault((fold, m), {}).setdefault(("EXP", lv), {})[lig] = g.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    return P


def gt_of(ref):
    return {("EXP", lv): {lig: g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float) for lig, g in ref[ref.Vertebra == lv].groupby("ProposedLigament")} for lv in LEVELS}


def pass_d(df, d_mm, matched):
    """Pass@d with the convention of metrics.summarize: pooled within class over the vertebrae, macro over classes."""
    rows = matched[matched.index.isin(df.index)]
    per = rows.groupby("ligament").apply(lambda g: (np.concatenate(g.dists.to_list()) <= d_mm).mean() * 100 if len(g) else np.nan,
                                         include_groups=False)
    return float(per.reindex([c for c in CLASSES if c in per.index]).mean()), per


def case_table(P, gt, tag):
    rows, dists = [], []
    from scipy.optimize import linear_sum_assignment
    for (fold, m), pred in P.items():
        df = evaluate(pred, gt, m)
        df.insert(0, "fold", fold)
        df.insert(0, "subset", tag)
        rows.append(df)
        for key, byl in gt.items():
            for lig, g in byl.items():
                p = (pred.get(key) or {}).get(lig)
                if p is None or not len(p):
                    dists.append({"subset": tag, "fold": fold, "method": m, "level": key[1], "ligament": lig, "dists": np.array([])})
                    continue
                d = np.linalg.norm(p[:, None] - g[None], axis=2)
                r, c = linear_sum_assignment(d)
                dists.append({"subset": tag, "fold": fold, "method": m, "level": key[1], "ligament": lig, "dists": d[r, c]})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(dists)


def summary_rows(C, D, ligs):
    out = []
    for (sub, fold, m), g in C.groupby(["subset", "fold", "method"]):
        s = summarize(g, [l for l in ligs if l in set(g.ligament)])
        dd = D[(D.subset == sub) & (D.fold == fold) & (D.method == m)]
        allp = np.concatenate([x for x in dd.dists if len(x)]) if len(dd) else np.array([])
        classes_ref = sorted(set(g.ligament))
        classes_out = sorted(set(g[~g.missing_prediction].ligament))
        complete = classes_out == classes_ref and s["missing_case_ligaments"] == 0
        # a macro average over the classes is reported only when every class has output (otherwise unavailable)
        row = {"subset": sub, "fold": fold, "method": m, "cases": s["cases"], "case_classes": s["case_ligaments"],
               "missing_case_classes": s["missing_case_ligaments"], "classes_with_output": len(classes_out), "classes_with_reference": len(classes_ref),
               "complete_output": complete, "n_ref": int(g.n_ref.sum()), "n_ref_with_output": int(g[~g.missing_prediction].n_ref.sum()),
               "n_pred": int(g.n_pred.sum()), "n_matched": int(g.n_matched.sum()),
               "macro_mae_mm": s["macro_mae_mm"] if complete else np.nan}
        # Pass@d as in Table 5 of the Expert-Annotated Dataset: share of matched pairs within d mm for each vertebra-class
        # case, averaged over the cases of a class, then over the classes (macro); per-class values are the case averages
        case_rate = {d_mm: dd.assign(r=dd.dists.apply(lambda x, d_=d_mm: (x <= d_).mean() * 100 if len(x) else np.nan)) for d_mm in (2, 3, 5)}
        per_class = {d_mm: t.dropna(subset=["r"]).groupby("ligament").r.mean() for d_mm, t in case_rate.items()}
        for d_mm in (2, 3, 5):
            row[f"pass{d_mm}_pct"] = float(per_class[d_mm].mean()) if complete else np.nan
        p5_case = g[~g.missing_prediction].groupby("ligament").pass5.mean()        # cross-check with metrics.pair_metrics
        assert np.allclose(p5_case.reindex(per_class[5].index).to_numpy(), per_class[5].to_numpy())
        row["pass5_pooled_within_class_pct"] = s["pass5"] if complete else np.nan  # convention of metrics.summarize, for reference
        na = (lambda v: v) if complete else (lambda v: np.nan)
        row.update({"pairs_mean_mm": na(float(allp.mean())), "pairs_median_mm": na(float(np.median(allp))), "pairs_sd_mm": na(float(allp.std(ddof=1))),
                    "pairs_iqr_mm": na(float(np.quantile(allp, .75) - np.quantile(allp, .25))), "pairs_rmse_mm": na(float(np.sqrt((allp ** 2).mean()))),
                    "r2p_mean_mm": na(s["ref_to_pred_mean_mm"]), "p2r_mean_mm": na(float(g.pred_to_ref_mean_mm.mean())),
                    "symmetric_mm": na(s["symmetric_nn_mm"]), "ref_within_5mm_pct": na(s["ref_pass5_all_mean"]),
                    **{f"mae_{k}": v for k, v in s["per_ligament_mae_mm"].items()},
                    **{f"pass5_{k}": float(per_class[5].get(k, np.nan)) for k in s["per_ligament_mae_mm"]}})
        out.append(row)
    return pd.DataFrame(out)


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == audit["reference_revised_sha256"]
    P = load(OUT / "a06_predict" / "predictions.csv")
    # SLD: the released implementation run in its intended environment, 3D Slicer + SlicerVMTK (c21; output for ALL and PLL)
    P.update(load(OUT / "c21_sld_full" / "predictions_sld_slicer_released.csv"))
    subsets = {"all": ref, "excl_rule_disagreement": ref[ref.position_rule_class == ref.ProposedLigament],
               "excl_linked": ref[ref.CandidateID != "L3-X17"], "excl_CL": ref[ref.ProposedLigament != "CL"]}
    Cs, Ds = [], []
    for name, r in subsets.items():
        c, d = case_table(P, gt_of(r), name)
        Cs.append(c)
        Ds.append(d)
    # class-agnostic: all classes of a vertebra pooled
    agn_gt = {("EXP", lv): {"all classes": ref[ref.Vertebra == lv][["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)} for lv in LEVELS}
    # only methods with output for every class of every vertebra (pooling a subset of classes would not be comparable)
    full = {k: pr for k, pr in P.items() if all(sum(x is not None and len(x) > 0 for x in v.values()) == len(CLASSES) for v in pr.values()) and len(pr) == len(LEVELS)}
    agn_P = {k: {key: {"all classes": np.vstack([x for x in v.values() if x is not None and len(x)])} for key, v in pr.items()} for k, pr in full.items()}
    c, d = case_table(agn_P, agn_gt, "all_agnostic")
    Cs.append(c)
    Ds.append(d)
    C, D = pd.concat(Cs, ignore_index=True), pd.concat(Ds, ignore_index=True)
    C.to_csv(O / "case_metrics.csv", index=False)
    D.assign(dists=D.dists.apply(lambda x: ";".join(f"{v:.6f}" for v in x))).to_csv(O / "matched_distances.csv", index=False)
    S = summary_rows(C, D, CLASSES + ["all classes"])
    # seed offsets 1-4 (GCZ, GCZ-RL; SLD does not use ICP seeds)
    seed = []
    for k in range(1, 5):
        Pk = load(OUT / "a06_predict" / f"seed_offset_{k}" / "predictions.csv", ["GCZ", "GCZ-RL"])
        ck, dk = case_table(Pk, gt_of(ref), f"seed_offset_{k}")
        seed.append(summary_rows(ck, dk, CLASSES))
    S = pd.concat([S] + seed, ignore_index=True)
    # macro average over the classes with SLD output (identical cases for every method), for the comparison with SLD
    sld_cls = [c for c in CLASSES if c in set(C[(C.subset == "all") & (C.method == "SLD") & ~C.missing_prediction].ligament)]
    S["sld_classes"] = ",".join(sld_cls)
    S["macro_mae_sld_classes_mm"] = S[[f"mae_{c}" for c in sld_cls]].mean(axis=1, skipna=False)
    S["pass5_sld_classes_pct"] = S[[f"pass5_{c}" for c in sld_cls]].mean(axis=1, skipna=False)
    S.to_csv(O / "summary.csv", index=False)
    prim = C[C.subset == "all"]
    # per vertebra: macro over the classes of each vertebra
    pv = []
    for (fold, m, lv), g in prim.groupby(["fold", "method", "level"]):
        s = summarize(g, [l for l in CLASSES if l in set(g.ligament)])
        pv.append({"fold": fold, "method": m, "level": lv, "classes": int(g.ligament.nunique()), "n_ref": int(g.n_ref.sum()),
                   "macro_mae_mm": s["macro_mae_mm"], "pass5_pct": s["pass5"]})
    pd.DataFrame(pv).to_csv(O / "per_vertebra.csv", index=False)
    # paired comparisons per vertebra-class case
    folds = sorted(f for f in prim.fold.unique() if f.startswith("fold_"))
    piv = prim.pivot_table(index=["fold", "level", "ligament"], columns="method", values="mae_mm")
    sld = prim[prim.method == "SLD"].set_index(["level", "ligament"]).mae_mm
    pair = []
    for f in folds:
        g = piv.loc[f]
        comps = [("GCZ-RL minus GCZ", g["GCZ-RL"], g["GCZ"]), ("GCZ-RL minus SLD", g["GCZ-RL"], sld.reindex(g.index))]
        for comp, a, b in comps:
            dlt = (a - b).dropna()
            pair.append({"fold": f, "comparison": comp, "cases": len(dlt), "lower": int((dlt < -0.01).sum()), "unchanged": int((dlt.abs() <= 0.01).sum()),
                         "higher": int((dlt > 0.01).sum()), "mean_delta_mm": float(dlt.mean())})
    pd.DataFrame(pair).to_csv(O / "paired_counts.csv", index=False)
    # per class (fold means) for the comparison figure, Panel B
    sb = S[S.subset == "all"]
    fig = []
    for m in [x for x in ("GCZ", "GCZ-RL", "SLD") if x in set(sb.method)]:
        g = sb[sb.method == m]
        for lig in CLASSES + ["Mean"]:
            kM, kP = ("macro_mae_mm", "pass5_pct") if lig == "Mean" else (f"mae_{lig}", f"pass5_{lig}")
            fig.append({"method": m, "ligament": lig, "MAE_mm": g[kM].mean(), "MAE_min": g[kM].min(), "MAE_max": g[kM].max(),
                        "Pass5_percent": g[kP].mean(), "Pass5_min": g[kP].min(), "Pass5_max": g[kP].max(), "runs": len(g)})
    pd.DataFrame(fig).to_csv(O / "per_class_for_figure.csv", index=False)
    # consistency with b02 (same MAE definition)
    b2 = pd.read_csv(OUT / "b02_score" / "summary_by_fold.csv")
    b2 = b2[(b2.subset == "all") & (b2.offset == 0) & (b2["mode"] == "class")].set_index(["fold", "method"]).macro_mae_mm
    mine = sb[sb.method.isin(["GCZ", "GCZ + projection", "GCZ-RL"])].set_index(["fold", "method"]).macro_mae_mm
    dev = float((mine - b2.reindex(mine.index)).abs().max())
    rec = {"metric_code": "code/ligament/metrics.py (evaluate, summarize)", "reference_sha256": audit["reference_revised_sha256"],
           "predictions_sha256": {"a06": sha256(OUT / "a06_predict" / "predictions.csv"), "sld_steps": sha256(OUT / "c21_sld_full" / "predictions_sld_slicer_released.csv")},
           "max_abs_difference_macro_mae_vs_b02_mm": dev}
    write_json(O / "score_record.json", rec)
    show = sb[["fold", "method", "macro_mae_mm", "pass5_pct", "pass2_pct", "pass3_pct", "r2p_mean_mm", "ref_within_5mm_pct", "missing_case_classes", "n_matched"]]
    print(show.round(3).to_string(index=False))
    print(pd.DataFrame(pair).round(3).to_string(index=False))
    print(pd.DataFrame(fig).round(2).to_string(index=False))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
