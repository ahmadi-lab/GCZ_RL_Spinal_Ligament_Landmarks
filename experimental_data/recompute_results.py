"""Recompute the Experimental results of the manuscript from the files of this archive (Python 3 with NumPy, pandas, SciPy).

Usage:  python recompute_results.py
Metric (code/metrics.py, the evaluator of the whole study): for every vertebra and ligament class, predicted landmarks and reference
landmarks are paired one-to-one (Hungarian); MAE is the mean paired distance, averaged over the vertebrae of a class and then over the
classes (macro); the reported value is the mean over the three folds.
"""
from pathlib import Path

import pandas as pd

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import metrics  # noqa: E402

CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]
ref = pd.read_csv(HERE / "reference" / "reference_revised.csv")
pred = pd.read_csv(HERE / "predictions" / "predictions_three_folds.csv")
gt = {("EXP", lv): {lig: g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float) for lig, g in ref[ref.Vertebra == lv].groupby("ProposedLigament")}
      for lv in LEVELS}
rows = []
for (fold, method), g in pred.groupby(["fold", "method"]):
    P = {}
    for (lv, lig), h in g.groupby(["level", "ligament"]):
        P.setdefault(("EXP", lv), {})[lig] = h.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    df = metrics.evaluate(P, gt, method)
    s = metrics.summarize(df, [c for c in CLASSES if c in set(df.ligament)])
    rows.append({"fold": fold, "method": method, "macro_mae_mm": s["macro_mae_mm"],
                 **{f"mae_{k}": v for k, v in s["per_ligament_mae_mm"].items()}})
R = pd.DataFrame(rows)
print(R[["fold", "method", "macro_mae_mm"]].round(3).to_string(index=False))
mean = R.groupby("method").macro_mae_mm.mean()
print("\nMacro-averaged MAE, mean of the three folds (mm):")
print(mean.round(2).to_string())
ref_values = pd.read_csv(HERE / "metrics" / "summary.csv")
ref_values = ref_values[ref_values.subset == "all"].groupby("method").macro_mae_mm.mean()
dev = max(abs(mean[m] - ref_values[m]) for m in mean.index)
print(f"\nMaximum difference to metrics/summary.csv: {dev:.2e} mm")
assert dev < 1e-6, "the recomputed values differ from the stored metrics"
print("OK: the stored metrics and the manuscript values are reproduced from the reference landmarks and the predictions.")
