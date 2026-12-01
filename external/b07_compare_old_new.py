"""B07 - INTERNAL AUDIT ONLY (not for the manuscript): results of the obsolete spring-endpoint evaluation (a07,
68 locations with classes from the position rule) next to the results against the revised candidate landmarks (b02,
69 candidates). The two references differ in location, number, and class, so the differences are not an effect of the
methods; the table documents what the revision removed and replaced."""
from __future__ import annotations

import pandas as pd

from common import OUT, out_dir

O = out_dir("b07_compare")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def main():
    old = pd.read_csv(OUT / "a07_score" / "summary_by_fold.csv")
    old = old[(old.variant == "raw") & (old.subset == "all")]
    new = pd.read_csv(OUT / "b02_score" / "summary_by_fold.csv")
    new = new[(new.subset == "all") & (new.offset == 0)]
    rows = []
    for mode in ("class", "agnostic"):
        for m in ("GCZ", "GCZ-RL"):
            for key in ("macro_mae_mm", "r2p_mean_mm", "p2r_mean_mm", "pass5_case_avg_pct", "ref_within_5mm_pct", "pred_within_5mm_pct", "n_ref", "n_matched"):
                a = old[(old["mode"] == mode) & (old.method == m)][key]
                b = new[(new["mode"] == mode) & (new.method == m)][key]
                rows.append({"mode": mode, "method": m, "metric": key, "old_spring_endpoints_mean": a.mean(), "old_min": a.min(), "old_max": a.max(),
                             "revised_candidates_mean": b.mean(), "revised_min": b.min(), "revised_max": b.max()})
    pd.DataFrame(rows).round(3).to_csv(O / "old_vs_revised_overall.csv", index=False)
    po = pd.read_csv(OUT / "a07_score" / "per_class.csv").groupby(["method", "ligament"]).agg(old_n=("n_ref", "first"), old_mae_mm=("mae_mm", "mean"))
    pn = pd.read_csv(OUT / "b02_score" / "per_class.csv").groupby(["method", "ligament"]).agg(revised_n=("n_ref", "first"), revised_mae_mm=("mae_mm", "mean"))
    t = po.join(pn, how="outer").reset_index()
    t["ligament"] = pd.Categorical(t.ligament, CLASSES, ordered=True)
    t = t[t.method.isin(["GCZ", "GCZ-RL"])].sort_values(["method", "ligament"])
    t.round(3).to_csv(O / "old_vs_revised_by_class.csv", index=False)
    print(pd.DataFrame(rows).round(2)[lambda d: d.metric.isin(["macro_mae_mm", "r2p_mean_mm", "pass5_case_avg_pct", "n_ref"])].to_string(index=False))
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
