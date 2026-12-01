"""A07b - Seed robustness: the external predictions recomputed with the ICP seeds shifted by
10000 * k (k = 0 main run, k = 1-4 a06 --offset k), scored exactly as the primary analysis
(raw reference locations, provisional classes).  Prespecified as a robustness analysis; no run
is selected."""
from __future__ import annotations

import pandas as pd

from common import LEVELS, OUT
from extmetrics import case_metrics, summarize

REF_CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def score(pred_csv):
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    pr = pd.read_csv(pred_csv)
    rows = []
    for (fold, m), g in pr.groupby(["fold", "method"]):
        cases = []
        for lv in LEVELS:
            for lig in REF_CLASSES:
                r = ref[(ref.Vertebra == lv) & (ref.ProposedLigament == lig)]
                if r.empty:
                    continue
                p = g[(g.level == lv) & (g.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy()
                met, _ = case_metrics(p if len(p) else None, r[["X_mm", "Y_mm", "Z_mm"]].to_numpy())
                cases.append({"ligament": lig, "level": lv, **met})
        s = summarize(pd.DataFrame(cases), REF_CLASSES)
        rows.append({"fold": fold, "method": m, "macro_mae_mm": s["macro_mae_mm"], "r2p_mean_mm": s["r2p_mean_mm"],
                     "pass5_case_avg_pct": s["pass5_case_avg_pct"], "ref_within_5mm_pct": s["ref_within_5mm_pct"]})
    return rows


def main():
    out = []
    runs = [(0, OUT / "a06_predict" / "predictions.csv")]
    runs += [(k, OUT / "a06_predict" / f"seed_offset_{k}" / "predictions.csv") for k in range(1, 10)
             if (OUT / "a06_predict" / f"seed_offset_{k}" / "predictions.csv").exists()]
    for k, p in runs:
        for r in score(p):
            out.append({"offset": k, **r})
        a = pd.read_csv(p.parent / "atlas_diagnostics.csv")
        print(k, "atlases:", ";".join(a.atlas_code))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "a07_score" / "seed_robustness.csv", index=False)
    print(df.groupby("method")[["macro_mae_mm", "r2p_mean_mm"]].agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
