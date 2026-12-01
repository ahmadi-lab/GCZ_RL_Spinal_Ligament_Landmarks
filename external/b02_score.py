"""B02 - Scoring of the frozen GCZ, GCZ + projection, and GCZ-RL predictions (a06, unchanged; seed offsets
1-4 for robustness) against the revised ANSYS candidate landmarks (b01).

Protocol (written before scoring, protocol.json): Hungarian matching within vertebra and class as in the
paper; all seven classes (CL now has candidates); MAE, median, SD, IQR, RMSE, max, Pass@2/3/5,
R->P, P->R, coverage; per class, per vertebra, per fold; paired GCZ-RL minus GCZ with relative change;
sensitivity: (i) the 8 candidates whose provisional class differs from the anatomical position rule
excluded, (ii) one of the two candidates derived from one original location excluded, (iii) ICP seed
offsets 0-4.  Confidence intervals are not computed (one specimen, five correlated vertebrae).
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from common import LEVELS, OUT, out_dir, sha256, write_json
from extmetrics import case_metrics, summarize

O = out_dir("b02_score")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL"]
PROTOCOL = {"written_before_scoring": True, "reference": "outputs/b01_revised/reference_revised.csv (69 candidate landmarks, provisional classes)",
            "primary_metric": "Hungarian-matched distance within vertebra and class, macro over classes, each of the three folds",
            "secondary": ["median, SD, IQR, RMSE, max of matched distances", "Pass@2/3/5", "R->P, P->R, symmetric",
                          "reference and prediction coverage within 5 mm", "per class, per vertebra", "paired GCZ-RL minus GCZ, relative change"],
            "sensitivity": ["8 candidates whose provisional class differs from the position rule excluded",
                            "L3-X17 excluded (second candidate of one original location)", "ICP seed offsets 0-4 (predictions of a06 --offset)"],
            "not_computed": "confidence intervals or significance tests (one specimen, five correlated vertebrae)"}


def load_pred(path):
    pr = pd.read_csv(path)
    P = {}
    for (fold, m, lv, lig), g in pr.groupby(["fold", "method", "level", "ligament"]):
        P.setdefault((fold, m, lv), {})[lig] = g.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    return P


def score(P, ref, subset_name, offset=0, keep_pairs=False):
    cases, pairs, points = [], [], []
    folds = sorted({k[0] for k in P})
    for fold in folds:
        for m in METHODS:
            for lv in LEVELS:
                pred = P.get((fold, m, lv), {})
                for lig in CLASSES:
                    g = ref[(ref.Vertebra == lv) & (ref.ProposedLigament == lig)]
                    if g.empty:
                        continue
                    met, det = case_metrics(pred.get(lig), g[["X_mm", "Y_mm", "Z_mm"]].to_numpy())
                    cases.append({"subset": subset_name, "offset": offset, "mode": "class", "fold": fold, "method": m, "level": lv, "ligament": lig, **met})
                    if det and keep_pairs:
                        for a, b, d in det["pairs"]:
                            pairs.append({"fold": fold, "method": m, "level": lv, "ligament": lig, "CandidateID": g.CandidateID.iloc[b],
                                          "pred_index": a, "distance_mm": d})
                        for j, cid in enumerate(g.CandidateID):
                            points.append({"fold": fold, "method": m, "level": lv, "ligament": lig, "CandidateID": cid, "nearest_pred_mm": float(det["r2p"][j])})
                G = ref[ref.Vertebra == lv]
                PP = [x for x in pred.values() if x is not None and len(x)]
                met, _ = case_metrics(np.vstack(PP) if PP else None, G[["X_mm", "Y_mm", "Z_mm"]].to_numpy())
                cases.append({"subset": subset_name, "offset": offset, "mode": "agnostic", "fold": fold, "method": m, "level": lv, "ligament": "all classes", **met})
    return pd.DataFrame(cases), pd.DataFrame(pairs), pd.DataFrame(points)


def main():
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == audit["reference_revised_sha256"], "reference changed after freezing"
    if not (O / "protocol.json").exists():
        write_json(O / "protocol.json", {**PROTOCOL, "written_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                         "reference_sha256": audit["reference_revised_sha256"],
                                         "predictions_sha256": sha256(OUT / "a06_predict" / "predictions.csv")})
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    subsets = {"all": ref, "excl_rule_disagreement": ref[ref.position_rule_class == ref.ProposedLigament],
               "excl_linked": ref[ref.CandidateID != "L3-X17"]}
    P0 = load_pred(OUT / "a06_predict" / "predictions.csv")
    C, pairs, points = [], None, None
    for name, r in subsets.items():
        c, p, q = score(P0, r, name, keep_pairs=(name == "all"))
        C.append(c)
        if name == "all":
            pairs, points = p, q
    for k in range(1, 5):
        f = OUT / "a06_predict" / f"seed_offset_{k}" / "predictions.csv"
        if f.exists():
            C.append(score(load_pred(f), ref, "all", offset=k)[0])
    C = pd.concat(C, ignore_index=True)
    C.to_csv(O / "case_metrics.csv", index=False)
    pairs.to_csv(O / "matched_pairs.csv", index=False)
    points.to_csv(O / "reference_point_distances.csv", index=False)
    S = []
    for (sub, off, mode, fold, m), g in C.groupby(["subset", "offset", "mode", "fold", "method"]):
        s = summarize(g, CLASSES if mode == "class" else ["all classes"])
        if sub == "all" and off == 0 and mode == "class":
            e = pairs[(pairs.fold == fold) & (pairs.method == m)].distance_mm
            s.update({"pooled_mean_mm": float(e.mean()), "pooled_median_mm": float(e.median()), "pooled_sd_mm": float(e.std(ddof=1)),
                      "pooled_iqr_mm": float(e.quantile(0.75) - e.quantile(0.25)), "pooled_rmse_mm": float(np.sqrt((e ** 2).mean())),
                      "pooled_p90_mm": float(e.quantile(0.9)), "pooled_max_mm": float(e.max())})
        S.append({"subset": sub, "offset": off, "mode": mode, "fold": fold, "method": m,
                  **{k: v for k, v in s.items() if not isinstance(v, dict)}, **{f"mae_{k}": v for k, v in s.get("per_class_mae_mm", {}).items()}})
    S = pd.DataFrame(S)
    S.to_csv(O / "summary_by_fold.csv", index=False)
    prim = C[(C.subset == "all") & (C.offset == 0) & (C["mode"] == "class")]
    pc = prim.groupby(["fold", "method", "ligament"]).agg(cases=("level", "size"), n_ref=("n_ref", "sum"), n_pred=("n_pred", "sum"),
                                                          n_matched=("n_matched", "sum"), mae_mm=("mae_mm", "mean"), median_case_mm=("median_mm", "mean"),
                                                          r2p_mean_mm=("r2p_mean_mm", "mean"), pass5_pct=("pass5_pct", "mean"),
                                                          ref_within_5mm_pct=("ref_within_5mm_pct", "mean")).reset_index()
    pc.to_csv(O / "per_class.csv", index=False)
    pl = []
    for (fold, m, lv), g in prim.groupby(["fold", "method", "level"]):
        s = summarize(g, CLASSES)
        pl.append({"fold": fold, "method": m, "level": lv, "classes": int(g.ligament.nunique()), "n_ref": s["n_ref"],
                   "macro_mae_mm": s.get("macro_mae_mm"), "r2p_mean_mm": s.get("r2p_mean_mm"),
                   "pass5_case_avg_pct": s.get("pass5_case_avg_pct"), "ref_within_5mm_pct": s.get("ref_within_5mm_pct")})
    pd.DataFrame(pl).to_csv(O / "per_level.csv", index=False)
    piv = prim.pivot_table(index=["fold", "level", "ligament"], columns="method", values=["mae_mm", "r2p_mean_mm"]).reset_index()
    piv.columns = ["__".join([c for c in col if c]) for col in piv.columns]
    for metric in ("mae_mm", "r2p_mean_mm"):
        piv[f"delta_{metric}_RL_minus_GCZ"] = piv[f"{metric}__GCZ-RL"] - piv[f"{metric}__GCZ"]
    piv.to_csv(O / "paired_differences.csv", index=False)
    cnt = []
    for fold, g in piv.groupby("fold"):
        d = g["delta_mae_mm_RL_minus_GCZ"].dropna()
        cnt.append({"fold": fold, "cases": len(d), "improved": int((d < -0.01).sum()), "unchanged": int((d.abs() <= 0.01).sum()),
                    "worse": int((d > 0.01).sum()), "mean_delta_mm": float(d.mean())})
    pd.DataFrame(cnt).to_csv(O / "paired_counts.csv", index=False)
    head = S[(S.subset == "all") & (S.offset == 0)][["mode", "fold", "method", "macro_mae_mm", "pooled_median_mm", "pooled_sd_mm", "r2p_mean_mm",
                                                       "pass5_case_avg_pct", "ref_within_5mm_pct", "n_ref", "n_matched"]]
    print(head.round(3).to_string(index=False))
    print(pd.DataFrame(cnt).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
