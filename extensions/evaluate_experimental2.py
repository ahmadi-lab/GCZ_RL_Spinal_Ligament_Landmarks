"""Score the frozen fold models of a run_loso2 run (all method families) and SLD (released, 3D Slicer + SlicerVMTK; c21) on the Experimental
Dataset against the 69 frozen candidate landmarks, with the metric code and conventions of the Expert-Annotated Dataset
evaluation (MAE and Pass@5 averaged over the vertebra-class cases of a class, then over the classes). A macro average over
all seven classes is reported only for methods with output for every class; for the comparison with SLD, the macro average
over the classes with SLD output (ALL, PLL as released) is reported for every method on identical cases.
Usage: python evaluate_experimental2.py <run tag>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import gczrl2 as g2
from metrics import evaluate  # noqa: E402

EXT = g2.EXT_OUT
OUTR = g2.OUT2
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]


def main(tag):
    ref = pd.read_csv(EXT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((EXT / "b01_revised" / "audit.json").read_text())
    assert __import__("hashlib").sha256((EXT / "b01_revised" / "reference_revised.csv").read_bytes()).hexdigest() == audit["reference_revised_sha256"]
    gt = {("EXP", lv): {l: g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float) for l, g in ref[ref.Vertebra == lv].groupby("ProposedLigament")} for lv in LEVELS}
    pred = pd.read_csv(OUTR / tag / "experimental_predictions.csv")
    a06 = pd.read_csv(EXT / "a06_predict" / "predictions.csv")
    sld = pd.read_csv(EXT / "c21_sld_full" / "predictions_sld_slicer_released.csv")
    runs = [(f, fold, g) for (f, fold), g in pred.groupby(["family", "fold"])]
    runs += [("GCZ", fold, g) for fold, g in a06[a06.method == "GCZ"].groupby("fold")]
    runs += [("SLD", "one run", sld)]
    tabs = []
    for fam, fold, g in runs:
        P = {}
        for (lv, lig), h in g.groupby(["level", "ligament"]):
            P.setdefault(("EXP", lv), {})[lig] = h.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
        t = evaluate(P, gt, fam)
        t.insert(0, "fold", fold)
        tabs.append(t)
    T = pd.concat(tabs, ignore_index=True)
    out = OUTR / tag / "experimental_scores"
    out.mkdir(exist_ok=True)
    T.to_csv(out / "case_metrics.csv", index=False)
    rows = []
    sld_cls = sorted(T[(T.method == "SLD") & ~T.missing_prediction].ligament.unique())
    for (fam, fold), t in T.groupby(["method", "fold"]):
        ok = t[~t.missing_prediction]
        pc = ok.groupby("ligament")[["mae_mm", "pass5"]].mean()
        complete = len(pc) == 7 and not t.missing_prediction.any()
        sub = pc.reindex(sld_cls)
        rows.append({"method": fam, "fold": fold, "classes_with_output": len(pc), "missing_cases": int(t.missing_prediction.sum()),
                     "macro_mae_mm": pc.mae_mm.mean() if complete else np.nan, "pass5_pct": pc.pass5.mean() if complete else np.nan,
                     "macro_mae_SLD_classes_mm": sub.mae_mm.mean() if sub.mae_mm.notna().all() else np.nan,
                     "pass5_SLD_classes_pct": sub.pass5.mean() if sub.pass5.notna().all() else np.nan,
                     **{f"mae_{l}": pc.mae_mm.get(l, np.nan) for l in CLASSES}, **{f"pass5_{l}": pc.pass5.get(l, np.nan) for l in CLASSES}})
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary_by_fold.csv", index=False)
    M = S.groupby("method", sort=False).agg(**{k: (k, "mean") for k in ["macro_mae_mm", "pass5_pct", "macro_mae_SLD_classes_mm", "pass5_SLD_classes_pct"]},
                                           mae_min=("macro_mae_mm", "min"), mae_max=("macro_mae_mm", "max"),
                                           **{f"mae_{l}": (f"mae_{l}", "mean") for l in CLASSES}, **{f"pass5_{l}": (f"pass5_{l}", "mean") for l in CLASSES})
    M.to_csv(out / "summary.csv")
    pv = []
    for (fam, fold, case), t in T.groupby(["method", "fold", "case"]):
        if not t.missing_prediction.any():
            pv.append({"method": fam, "fold": fold, "level": case.split("_")[-1], "macro_mae_mm": t.mae_mm.mean(), "pass5_pct": t.pass5.mean()})
    pd.DataFrame(pv).to_csv(out / "per_vertebra.csv", index=False)
    print("SLD classes:", sld_cls)
    print(M[["macro_mae_mm", "mae_min", "mae_max", "pass5_pct", "macro_mae_SLD_classes_mm", "pass5_SLD_classes_pct"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
