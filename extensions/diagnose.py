"""Per-landmark diagnosis of the residual correction on both datasets.

For every reference landmark (Experimental Dataset: the 69 candidates, per fold; Expert-Annotated Dataset: the matched
expert points of every GCZ landmark) the Hungarian partner among the GCZ points and among the corrected points of its
vertebra and class is found; the corrected point i derives from GCZ point i, so its correction vector is
corrected[i] - gcz[i]. Recorded: reference, GCZ point and error, corrected point and error, correction vector, change of
error, dominant axis (LR, AP, SI) of the remaining deviation, and a failure class:
  unchanged    |correction| < 0.01 mm (alpha = 0 or projection back to the GCZ vertex)
  improved     error reduced by more than 0.25 mm
  harmful      error increased by more than 0.25 mm
  neutral      otherwise
Usage: python diagnose.py <method-predictions.csv> <family> <dataset: A|B> <out.csv>
       (B: the frozen fold predictions on the Experimental Dataset; A: predictions of run_loso2 on the 14 vertebrae)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import gczrl2 as g2

EXT = g2.EXT_OUT


def pairs(P, G):
    d = np.linalg.norm(P[:, None] - G[None], axis=2)
    r, c = linear_sum_assignment(d)
    return dict(zip(c, r)), d


def classify(e0, e1, corr):
    if np.linalg.norm(corr) < 0.01:
        return "unchanged"
    if e1 < e0 - 0.25:
        return "improved"
    if e1 > e0 + 0.25:
        return "harmful"
    return "neutral"


def run(pred, family, dataset):
    rows = []
    if dataset == "B":
        ref = pd.read_csv(EXT / "b01_revised" / "reference_revised.csv")
        a06 = pd.read_csv(EXT / "a06_predict" / "predictions.csv")
        P = pred[pred.family == family] if "family" in pred else pred
        for fold in sorted(P.fold.unique()):
            for (lv, lig), gref in ref.groupby(["Vertebra", "ProposedLigament"]):
                G = gref[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
                gz = a06[(a06.fold == fold) & (a06.method == "GCZ") & (a06.level == lv) & (a06.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
                rl = P[(P.fold == fold) & (P.level == lv) & (P.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
                if not len(gz) or not len(rl):
                    continue
                m0, d0 = pairs(gz, G)
                m1, d1 = pairs(rl, G)
                for j, c in enumerate(gref.itertuples()):
                    if j not in m0 or j not in m1:
                        continue
                    i0, i1 = m0[j], m1[j]
                    corr = rl[i1] - gz[i1]
                    dev = rl[i1] - G[j]
                    rows.append({"dataset": "Experimental", "family": family, "fold": fold, "vertebra": lv, "ligament": lig, "reference_id": c.CandidateID,
                                 "part": c.Part if isinstance(c.Part, str) else "", "side": c.Side if isinstance(c.Side, str) else "",
                                 "ref_x": G[j, 0], "ref_y": G[j, 1], "ref_z": G[j, 2], "gcz_x": gz[i0, 0], "gcz_y": gz[i0, 1], "gcz_z": gz[i0, 2],
                                 "corr_x": rl[i1, 0], "corr_y": rl[i1, 1], "corr_z": rl[i1, 2], "error_gcz_mm": d0[i0, j], "error_corrected_mm": d1[i1, j],
                                 "correction_x": corr[0], "correction_y": corr[1], "correction_z": corr[2], "correction_mm": float(np.linalg.norm(corr)),
                                 "change_mm": d1[i1, j] - d0[i0, j], "dominant_axis": ["LR", "AP", "SI"][int(np.argmax(np.abs(dev)))],
                                 "abs_LR": abs(dev[0]), "abs_AP": abs(dev[1]), "abs_SI": abs(dev[2]),
                                 "class": classify(d0[i0, j], d1[i1, j], corr)})
    else:
        import cases
        P = pred[pred.family == family]
        for (pat, lv, lig), g in P.groupby(["patient", "level", "ligament"]):
            gt = (cases.landmarks(pat, lv) or {}).get(lig)
            if gt is None:
                continue
            G = np.atleast_2d(gt)
            g = g.sort_values("point_index")
            gz, rl = g[["gcz_x", "gcz_y", "gcz_z"]].to_numpy(float), g[["x", "y", "z"]].to_numpy(float)
            m0, d0 = pairs(gz, G)
            m1, d1 = pairs(rl, G)
            for j in set(m0) & set(m1):
                i0, i1 = m0[j], m1[j]
                corr = rl[i1] - gz[i1]
                dev = rl[i1] - G[j]
                rows.append({"dataset": "Expert-Annotated", "family": family, "fold": g.fold.iloc[0], "vertebra": f"{g.case.iloc[0]}", "ligament": lig,
                             "reference_id": f"{g.case.iloc[0]}-{lig}-{j}", "ref_x": G[j, 0], "ref_y": G[j, 1], "ref_z": G[j, 2],
                             "gcz_x": gz[i0, 0], "gcz_y": gz[i0, 1], "gcz_z": gz[i0, 2], "corr_x": rl[i1, 0], "corr_y": rl[i1, 1], "corr_z": rl[i1, 2],
                             "error_gcz_mm": d0[i0, j], "error_corrected_mm": d1[i1, j], "correction_x": corr[0], "correction_y": corr[1],
                             "correction_z": corr[2], "correction_mm": float(np.linalg.norm(corr)), "change_mm": d1[i1, j] - d0[i0, j],
                             "dominant_axis": ["LR", "AP", "SI"][int(np.argmax(np.abs(dev)))], "abs_LR": abs(dev[0]), "abs_AP": abs(dev[1]),
                             "abs_SI": abs(dev[2]), "class": classify(d0[i0, j], d1[i1, j], corr)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pred = pd.read_csv(sys.argv[1])
    if "method" in pred and "family" not in pred:
        pred = pred[pred.method == sys.argv[2]].assign(family=sys.argv[2])
    df = run(pred, sys.argv[2], sys.argv[3])
    Path(sys.argv[4]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sys.argv[4], index=False)
    s = df.groupby("ligament")[["error_gcz_mm", "error_corrected_mm", "change_mm"]].mean().round(2)
    s["harmful"] = df.groupby("ligament")["class"].apply(lambda x: int((x == "harmful").sum()))
    s["improved"] = df.groupby("ligament")["class"].apply(lambda x: int((x == "improved").sum()))
    s["unchanged"] = df.groupby("ligament")["class"].apply(lambda x: int((x == "unchanged").sum()))
    print(s.to_string())
    print(df["class"].value_counts().to_dict(), "| dominant axis:", df.dominant_axis.value_counts().to_dict())
