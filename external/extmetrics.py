"""Metrics for the additional anatomical evaluation (shared by scoring, tables and tests).

Within one vertebra and one class (or all classes pooled for the label-free analysis), P are the
predicted points and G the reference points.
  matched pairs   one-to-one Hungarian assignment minimizing total distance (min(|P|,|G|) pairs),
                  as in the primary evaluation of the paper (metrics.pair_metrics)
  MAE, median, RMSE, max, Pass@2/3/5   over the matched pairs (conditional on matching)
  matched reference coverage   n_matched / |G|  (paper definition)
  R->P            distance from every reference point to its nearest prediction
  P->R            distance from every prediction to its nearest reference point
  symmetric       0.5 * (mean R->P + mean P->R), equal weight per direction
  reference within d  % of reference points with a prediction within d mm (coverage-aware)
  prediction within d % of predictions with a reference point within d mm
Missing predictions are flagged and never turned into zero error.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

THRESH = (2.0, 3.0, 5.0)


def case_metrics(pred, ref):
    out = {"n_pred": 0, "n_ref": 0, "n_matched": 0, "missing_prediction": True}
    g = None if ref is None else np.atleast_2d(np.asarray(ref, float))
    if g is None or g.size == 0:
        out["no_reference"] = True
        return out, None
    out["n_ref"] = len(g)
    out["no_reference"] = False
    if pred is None or len(pred) == 0:
        for d in THRESH:
            out[f"ref_within_{d:g}mm_pct"] = 0.0
        return out, None
    p = np.atleast_2d(np.asarray(pred, float))
    d = np.linalg.norm(p[:, None, :] - g[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(d)
    md = d[ri, ci]
    r2p = cKDTree(p).query(g)[0]
    p2r = cKDTree(g).query(p)[0]
    out.update({"n_pred": len(p), "n_matched": len(md), "missing_prediction": False,
                "mae_mm": float(md.mean()), "median_mm": float(np.median(md)), "rmse_mm": float(np.sqrt((md ** 2).mean())),
                "sd_mm": float(md.std(ddof=1)) if len(md) > 1 else 0.0, "max_mm": float(md.max()),
                "matched_ref_coverage_pct": 100.0 * len(md) / len(g),
                "r2p_mean_mm": float(r2p.mean()), "p2r_mean_mm": float(p2r.mean()),
                "symmetric_mm": float(0.5 * (r2p.mean() + p2r.mean()))})
    for th in THRESH:
        out[f"pass{th:g}_pct"] = float((md <= th).mean() * 100)
        out[f"n_pass{th:g}"] = int((md <= th).sum())
        out[f"ref_within_{th:g}mm_pct"] = float((r2p <= th).mean() * 100)
        out[f"pred_within_{th:g}mm_pct"] = float((p2r <= th).mean() * 100)
    detail = {"pairs": [(int(a), int(b), float(x)) for a, b, x in zip(ri, ci, md)], "r2p": r2p, "p2r": p2r}
    return out, detail


def summarize(df, classes):
    """Aggregation of case rows (one row per vertebra x class with reference points).

    macro MAE  = mean over classes of the mean case-level matched error (paper convention);
    Pass@d     = mean over vertebra-class cases (paper convention) and pooled over matched pairs;
    R->P, P->R, symmetric, coverage = mean over cases.
    """
    ok = df[~df.missing_prediction]
    s = {"cases": int(len(df)), "cases_missing_prediction": int(df.missing_prediction.sum()),
         "missing_output_rate_pct": float(100 * df.missing_prediction.mean()) if len(df) else np.nan,
         "n_ref": int(df.n_ref.sum()), "n_matched": int(ok.n_matched.sum()), "n_pred": int(ok.n_pred.sum())}
    if ok.empty:
        return s
    per_cls = ok.groupby("ligament").mae_mm.mean().reindex([c for c in classes if c in set(ok.ligament)])
    s["macro_mae_mm"] = float(per_cls.mean())
    s["case_mean_mae_mm"] = float(ok.mae_mm.mean())
    s["per_class_mae_mm"] = {k: float(v) for k, v in per_cls.items()}
    for th in THRESH:
        s[f"pass{th:g}_case_avg_pct"] = float(ok[f"pass{th:g}_pct"].mean())
        s[f"pass{th:g}_pooled_pct"] = float(100 * ok[f"n_pass{th:g}"].sum() / ok.n_matched.sum())
        s[f"ref_within_{th:g}mm_pct"] = float((df[f"ref_within_{th:g}mm_pct"].fillna(0) * df.n_ref).sum() / df.n_ref.sum())
        s[f"pred_within_{th:g}mm_pct"] = float((ok[f"pred_within_{th:g}mm_pct"] * ok.n_pred).sum() / ok.n_pred.sum())
    s["matched_ref_coverage_pct"] = float((ok.n_matched.sum() / df.n_ref.sum()) * 100)
    s["r2p_mean_mm"] = float(ok.r2p_mean_mm.mean())
    s["p2r_mean_mm"] = float(ok.p2r_mean_mm.mean())
    s["symmetric_mm"] = float(ok.symmetric_mm.mean())
    return s
