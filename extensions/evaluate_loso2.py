"""Score the outer-fold predictions of run_loso2 on the Expert-Annotated Dataset (held-out annotations are read here only).

Metric code: code/ligament/metrics.py (evaluate). MAE: per vertebra-class case, averaged over the cases of a class, then over
the classes; Pass@5: share of matched pairs within 5 mm per case, averaged in the same way (Table 5 convention).
Paired comparisons with GCZ-RL over the 98 vertebra-class cases: two-sided Wilcoxon signed-rank test, and the 95% interval
of the difference in macro MAE by a cluster bootstrap over the 14 vertebrae (5000 replicates; random generator seed 0 over the sorted vertebra keys and percentile limits, the
convention of paper/make_paper_numbers.py, so that the intervals against GCZ and SLD equal the published ones).
Usage: python evaluate_loso2.py <run tag> [<run tag> ...]   (several tags: seed runs, summarized as mean and range)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import gczrl2 as g2
from gczrl2 import cases, LIGAMENTS
from metrics import evaluate  # noqa: E402

OUTR = g2.OUT2
P2 = g2.REPO / "part2_patient_loso_14" / "outputs"
# SLD of the paper: the released implementation run in 3D Slicer with SlicerVMTK (primary outputs regenerated 28 November 2026)
P2_SLD = g2.REPO / "part2_patient_loso_14" / "outputs"


def gt_dict(keys):
    return {k: cases.landmarks(*k) for k in keys}


def case_table(pred, method):
    P = {}
    for (pat, lv, lig), g in pred.groupby(["patient", "level", "ligament"]):
        P.setdefault((pat, lv), {})[lig] = g.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    return evaluate(P, gt_dict(sorted(P)), method)


def macro(df):
    pc = df[~df.missing_prediction].groupby("ligament")[["mae_mm", "pass5"]].mean().reindex(LIGAMENTS)
    return pc, float(pc.mae_mm.mean()), float(pc.pass5.mean())


def boot_ci(a, b, n=5000, seed=0):
    """a, b: case tables of two methods (same cases); 95% interval of macro MAE(a) - macro MAE(b) over vertebrae."""
    rng = np.random.default_rng(seed)
    cases_ = sorted(a.case.unique())
    A, B = a.set_index(["case", "ligament"]).mae_mm, b.set_index(["case", "ligament"]).mae_mm
    diffs = []
    for _ in range(n):
        pick = rng.choice(cases_, len(cases_), replace=True)
        ia = pd.concat([A.xs(c, level="case", drop_level=False) for c in pick])
        ib = pd.concat([B.xs(c, level="case", drop_level=False) for c in pick])
        diffs.append(ia.groupby(level="ligament").mean().mean() - ib.groupby(level="ligament").mean().mean())
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def score_run(tag):
    pred = pd.read_csv(OUTR / tag / "predictions_expert_annotated.csv")
    tabs = {fam: case_table(g, fam) for fam, g in pred.groupby("family")}
    gz = pd.read_csv(P2 / "predictions_gcz.csv")
    tabs["GCZ"] = case_table(gz, "GCZ")
    sld = pd.read_csv(P2_SLD / "predictions_sld.csv")
    tabs["SLD"] = case_table(sld, "SLD")
    rows, per_class, per_vert, per_subj = [], [], [], []
    ref = tabs["GCZ-RL"].set_index(["case", "ligament"]).mae_mm
    for fam, t in tabs.items():
        pc, m, p5 = macro(t)
        d = (t.set_index(["case", "ligament"]).mae_mm - ref.reindex(t.set_index(["case", "ligament"]).index)).dropna()
        p = float(wilcoxon(d[d.abs() > 0]).pvalue) if (d.abs() > 0).sum() >= 5 else float("nan")
        rows.append({"run": tag, "method": fam, "macro_mae_mm": m, "pass5_pct": p5, "cases": int(len(t)),
                     "vs_GCZRL_lower": int((d < -1e-9).sum()), "vs_GCZRL_equal": int((d.abs() <= 1e-9).sum()), "vs_GCZRL_higher": int((d > 1e-9).sum()),
                     "vs_GCZRL_wilcoxon_p": p})
        per_class += [{"run": tag, "method": fam, "ligament": l, "mae_mm": pc.loc[l, "mae_mm"], "pass5_pct": pc.loc[l, "pass5"]} for l in LIGAMENTS]
        for c, g in t.groupby("case"):
            per_vert.append({"run": tag, "method": fam, "case": c, "macro_mae_mm": g.mae_mm.mean(), "pass5_pct": g.pass5.mean()})
        for s, g in t.groupby("subject"):
            per_subj.append({"run": tag, "method": fam, "subject": s, "macro_mae_mm": g.groupby("ligament").mae_mm.mean().mean()})
    return pd.DataFrame(rows), pd.DataFrame(per_class), pd.DataFrame(per_vert), pd.DataFrame(per_subj), tabs


def main(tags):
    allr, allc, allv, alls = [], [], [], []
    for tag in tags:
        r, c, v, s, tabs = score_run(tag)
        if tag == tags[0]:
            ci = {fam: boot_ci(tabs[fam], tabs["GCZ-RL"]) for fam in tabs if fam not in ("GCZ-RL",)}
            r["ci95_diff_vs_GCZRL_mm"] = r.method.map(lambda f: ci.get(f, (np.nan, np.nan)))
            for fam, t in tabs.items():
                t.to_csv(OUTR / tag / f"case_metrics_{fam.replace(' ', '_').replace('+', 'plus')}.csv", index=False)
        allr.append(r), allc.append(c), allv.append(v), alls.append(s)
    R, C, V, S = (pd.concat(x, ignore_index=True) for x in (allr, allc, allv, alls))
    dest = OUTR / ("summary_" + "_".join(tags))
    dest.mkdir(exist_ok=True)
    R.to_csv(dest / "overall.csv", index=False)
    C.to_csv(dest / "per_class.csv", index=False)
    V.to_csv(dest / "per_vertebra.csv", index=False)
    S.to_csv(dest / "per_subject.csv", index=False)
    show = R.groupby("method", sort=False)[["macro_mae_mm", "pass5_pct", "vs_GCZRL_lower", "vs_GCZRL_higher"]].agg(["mean", "min", "max"]) if len(tags) > 1 else R
    print(show.round(3).to_string())
    print(C[C.run == tags[0]].pivot(index="method", columns="ligament", values="mae_mm")[LIGAMENTS].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
