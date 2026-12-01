"""LaTeX table rows of the extension experiments of the residual correction (from evaluate_loso2 and evaluate_experimental2
outputs only). GCZ-RL2 is the internal label of the combination defined by the pre-specified rule; it is not a proposed
method, and the manuscript tables show it as "Pre-specified combination" (Supplementary Section S22).

tab_s_ext_ablation    Expert-Annotated Dataset: every method family; macro MAE and Pass@5 of seed 0 with the range over the
                      seed runs, cases lower / equal / higher than GCZ-RL, Wilcoxon p, 95% bootstrap interval of the
                      difference to GCZ-RL; Experimental Dataset macro MAE of the frozen fold models (mean, range)
tab_s_ext_class       per-class MAE and Pass@5 of GCZ, GCZ-RL, GCZ-RL2, SLD on the Expert-Annotated Dataset
tab_s_ext_selection   configuration selected by GCZ-RL2 for each class and fold
tab_ext_gczrl2        Experimental Dataset per class: GCZ, GCZ-RL, GCZ-RL2 (fold mean) and SLD (one run)
Usage: python tables2.py <primary tag> <summary folder>
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import gczrl2 as g2

OUTR = g2.OUT2
TAB = g2.MS_DIR / "tables"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
ORDER = ["GCZ", "GCZ-RL", "Geometry-aware", "Confidence-aware", "Geometry+confidence", "Ligament-specific", "Augmentation", "Random forest",
         "Gradient boosting", "MLP", "GCZ-RL2", "SLD"]
DISPLAY = {"GCZ-RL2": "Pre-specified combination", "MLP": "Perceptron", "Geometry+confidence": "Geometry + confidence"}


def n(x, d):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{d}f}".replace("-", "$-$"))


def write(name, lines):
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name)


def ablation(tag, summ):
    ov = pd.read_csv(OUTR / summ / "overall.csv")
    p0 = ov[ov.run == tag].set_index("method")
    rng = ov.groupby("method")[["macro_mae_mm", "pass5_pct"]].agg(["min", "max"])
    nruns = ov.run.nunique()
    B = pd.read_csv(OUTR / tag / "experimental_scores" / "summary.csv").set_index("method")
    lines = []
    for m in ORDER:
        if m not in p0.index:
            continue
        r = p0.loc[m]
        seeded = m not in ("GCZ", "SLD") and nruns > 1
        mae = n(r.macro_mae_mm, 3) + (f" ({n(rng.loc[m, ('macro_mae_mm', 'min')], 3)}--{n(rng.loc[m, ('macro_mae_mm', 'max')], 3)})" if seeded else "")
        p5 = n(r.pass5_pct, 1) + (f" ({n(rng.loc[m, ('pass5_pct', 'min')], 1)}--{n(rng.loc[m, ('pass5_pct', 'max')], 1)})" if seeded else "")
        cmp_ = "--" if m == "GCZ-RL" else f"{int(r.vs_GCZRL_lower)}/{int(r.vs_GCZRL_equal)}/{int(r.vs_GCZRL_higher)}"
        p = "--" if m == "GCZ-RL" or np.isnan(r.vs_GCZRL_wilcoxon_p) else (f"{r.vs_GCZRL_wilcoxon_p:.3f}" if r.vs_GCZRL_wilcoxon_p >= 0.001 else "$<$0.001")
        ci = r.get("ci95_diff_vs_GCZRL_mm")
        if m == "GCZ-RL" or not isinstance(ci, str):
            ci = "--"
        else:
            lo, hi = (float(v) for v in ci.strip("()").split(","))
            ci = f"{n(lo, 3)} to {n(hi, 3)}"
        b = B.loc[m] if m in B.index else None
        if m == "SLD":                 # SLD is compared on the Expert-Annotated Dataset only (final comparison structure, 29 November 2026)
            bm = "--"
        else:
            bm = "n/a" if b is None or np.isnan(b.macro_mae_mm) else f"{b.macro_mae_mm:.2f} ({b.mae_min:.2f}--{b.mae_max:.2f})"
        name = DISPLAY.get(m, m)
        lines.append(f"{name} & {mae} & {p5} & {cmp_} & {p} & {ci} & {bm} \\\\")
        if m in ("GCZ-RL", "MLP"):
            lines.append("\\midrule")
    write("tab_s_ext_ablation.tex", lines)


def per_class(tag, summ):
    pc = pd.read_csv(OUTR / summ / "per_class.csv")
    pc = pc[pc.run == tag].set_index(["method", "ligament"])
    ov = pd.read_csv(OUTR / summ / "overall.csv")
    ov = ov[ov.run == tag].set_index("method")
    M = ["GCZ", "GCZ-RL", "GCZ-RL2", "SLD"]
    lines = [f"{l} & " + " & ".join(n(pc.loc[(m, l), "mae_mm"], 3) for m in M) + " & " + " & ".join(n(pc.loc[(m, l), "pass5_pct"], 1) for m in M) + " \\\\" for l in CLASSES]
    lines.append("\\midrule")
    lines.append("Macro mean & " + " & ".join(n(ov.loc[m, "macro_mae_mm"], 3) for m in M) + " & " + " & ".join(n(ov.loc[m, "pass5_pct"], 1) for m in M) + " \\\\")
    write("tab_s_ext_class.tex", lines)


def selection(tag):
    s = pd.read_csv(OUTR / tag / "selection.csv")
    s = s[s.family == "GCZ-RL2"]
    lines = []
    for lig in CLASSES:
        cells = []
        for fold in ("fold_held_S01", "fold_held_S02", "fold_held_S03"):
            r = s[(s.fold == fold) & (s.ligament == lig)].iloc[0]
            f, est, scope, aug = r.config.split("|")
            parts = [est]
            if f == "F1":
                parts.append("geom.")
            if scope == "class":
                parts.append("per class")
            if aug == "aug":
                parts.append("aug.")
            if r.kappa > 0:
                parts.append(f"$\\kappa$={r.kappa:g}")
            cells.append(", ".join(parts) + f"; $\\alpha$={r.alpha:g}")
        lines.append(f"{lig} & " + " & ".join(cells) + " \\\\")
    write("tab_s_ext_selection.tex", lines)


def experimental(tag):
    S = pd.read_csv(OUTR / tag / "experimental_scores" / "summary_by_fold.csv")
    M = ["GCZ", "GCZ-RL", "GCZ-RL2", "SLD"]

    def cell(m, k, d):
        x = S[S.method == m][k].dropna()
        if not len(x):
            return "n/o"
        return f"{x.mean():.{d}f}" + (f" ({x.min():.{d}f}--{x.max():.{d}f})" if len(x) > 1 and x.max() - x.min() > 10 ** -d / 2 else "")

    lines = [f"{l} & " + " & ".join(cell(m, f"mae_{l}", 2) for m in M) + " & " + " & ".join(cell(m, f"pass5_{l}", 1) for m in M) + " \\\\" for l in CLASSES]
    lines.append("\\midrule")
    lines.append("Macro mean, 7 classes & " + " & ".join(cell(m, "macro_mae_mm", 2).replace("n/o", "n/a") for m in M) + " & "
                 + " & ".join(cell(m, "pass5_pct", 1).replace("n/o", "n/a") for m in M) + " \\\\")
    sld_cls = [l for l in CLASSES if S[S.method == "SLD"][f"mae_{l}"].notna().any()]
    lines.append(f"Macro mean, {', '.join(sld_cls)} & " + " & ".join(cell(m, "macro_mae_SLD_classes_mm", 2) for m in M) + " & "
                 + " & ".join(cell(m, "pass5_SLD_classes_pct", 1) for m in M) + " \\\\")
    write("tab_s_ext_experimental.tex", lines)


if __name__ == "__main__":
    tag, summ = sys.argv[1], sys.argv[2]
    ablation(tag, summ)
    per_class(tag, summ)
    selection(tag)
    experimental(tag)
