"""A10 - LaTeX tables of the additional anatomical evaluation, written from the outputs only.

Values over folds are given as mean (minimum-maximum) of the three frozen folds; the folds share
the external specimen and are not independent samples.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import BASE, FINAL, MS_DIR, LEVELS, OUT

TAB = MS_DIR / "tables"
TAB.mkdir(parents=True, exist_ok=True)
S07, S08 = OUT / "a07_score", OUT / "a08_convention_posthoc"
REF_CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL"]
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL"]


def num(v, d):
    s = f"{v:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def mr(x, d=2):
    x = np.asarray(x, float)
    if np.allclose(x.min(), x.max(), atol=0.5 * 10 ** -d):
        return num(x.mean(), d)
    sep = " to " if x.min() < 0 else "--"
    return f"{num(x.mean(), d)} ({num(x.min(), d)}{sep}{num(x.max(), d)})"


def write(name, lines):
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name)


def dataset_table():
    qc = json.loads((OUT / "a01_audit" / "mesh_qc.json").read_text())
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    lines = []
    tot = {"nodes": 0, "elements": 0, "v": 0, "t": 0, "n": 0}
    for q in qc:
        lv = q["vertebra"]
        r = ref[ref.Vertebra == lv]
        cls = ", ".join(f"{l} {int((r.ProposedLigament == l).sum())}" for l in REF_CLASSES if (r.ProposedLigament == l).any())
        o = q["outer"]
        lines.append(f"{lv} & {q['nodes']:,} & {q['elements']:,} & {o['vertices']:,} & {o['triangles']:,} & "
                     f"{o['edge_length_mm_median']:.2f} & {len(r)} & {cls} & {r.surface_distance_mm.mean():.2f} "
                     f"({r.surface_distance_mm.min():.2f}--{r.surface_distance_mm.max():.2f}) \\\\")
        tot["nodes"] += q["nodes"]; tot["elements"] += q["elements"]; tot["v"] += o["vertices"]; tot["t"] += o["triangles"]; tot["n"] += len(r)
    cls = ", ".join(f"{l} {int((ref.ProposedLigament == l).sum())}" for l in REF_CLASSES)
    lines.append("\\midrule")
    lines.append(f"Total & {tot['nodes']:,} & {tot['elements']:,} & {tot['v']:,} & {tot['t']:,} & & {tot['n']} & {cls} & "
                 f"{ref.surface_distance_mm.mean():.2f} ({ref.surface_distance_mm.min():.2f}--{ref.surface_distance_mm.max():.2f}) \\\\")
    write("tab_ext_dataset.tex", [l.replace(",", "{,}") if False else l for l in lines])


def overall_table():
    S = pd.read_csv(S07 / "summary_by_fold.csv")
    cls = S[(S.variant == "raw") & (S.subset == "all") & (S["mode"] == "class")]
    agn = S[(S.variant == "raw") & (S.subset == "all") & (S["mode"] == "agnostic")]
    rows = [("Matched distance, macro over classes (mm)", "macro_mae_mm", cls, 2),
            ("Matched distance, median of pairs (mm)", "pooled_median_mm", cls, 2),
            ("Matched distance, RMSE of pairs (mm)", "pooled_rmse_mm", cls, 2),
            ("Pass@2 mm (\\%)", "pass2_case_avg_pct", cls, 1),
            ("Pass@3 mm (\\%)", "pass3_case_avg_pct", cls, 1),
            ("Pass@5 mm (\\%)", "pass5_case_avg_pct", cls, 1),
            ("Matched reference coverage (\\%)", "matched_ref_coverage_pct", cls, 1),
            ("Reference locations within 5 mm of a prediction (\\%)", "ref_within_5mm_pct", cls, 1),
            ("Predictions within 5 mm of a reference location (\\%)", "pred_within_5mm_pct", cls, 1),
            ("Reference to prediction, R$\\to$P (mm)", "r2p_mean_mm", cls, 2),
            ("Prediction to reference, P$\\to$R (mm)", "p2r_mean_mm", cls, 2),
            ("Symmetric distance (mm)", "symmetric_mm", cls, 2),
            ("Class-agnostic R$\\to$P (mm)", "r2p_mean_mm", agn, 2),
            ("Class-agnostic matched distance (mm)", "macro_mae_mm", agn, 2)]
    lines = []
    for lab, key, df, d in rows:
        vals = [mr(df[df.method == m][key], d) for m in METHODS]
        lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    n = cls[cls.method == "GCZ-RL"].iloc[0]
    lines.append("\\midrule")
    lines.append(f"Vertebra--class cases; reference locations; matched pairs & \\multicolumn{{3}}{{c}}{{{int(n.cases)}; {int(n.n_ref)}; "
                 f"{int(n.n_matched)} per fold}} \\\\")
    write("tab_ext_overall.tex", lines)


def class_table():
    C = pd.read_csv(S07 / "case_metrics.csv")
    C = C[(C.variant == "raw") & (C.subset == "all") & (C["mode"] == "class")]
    F = pd.read_csv(S07 / "region_feasibility.csv")
    F = F[(F.variant == "raw") & (F.zone == "projection")]
    lines = []
    for lig in REF_CLASSES:
        g = C[C.ligament == lig]
        one = g[(g.method == "GCZ") & (g.fold == "fold_held_S01")]
        vals = []
        for m in ("GCZ", "GCZ-RL"):
            per_fold = g[g.method == m].groupby("fold")
            vals.append(mr(per_fold.mae_mm.mean()))
        for m in ("GCZ", "GCZ-RL"):
            vals.append(mr(g[g.method == m].groupby("fold").r2p_mean_mm.mean()))
        d = (g[g.method == "GCZ-RL"].groupby("fold").mae_mm.mean() - g[g.method == "GCZ"].groupby("fold").mae_mm.mean())
        f = F[F.ligament == lig]
        inside = 100 * f.groupby("fold").n_inside.sum() / f.groupby("fold").n_ref.sum()
        lines.append(f"{lig} & {int(one.n_ref.sum())} & {one.level.nunique()} & {int(g[g.method == 'GCZ-RL'].groupby('fold').n_matched.sum().iloc[0])} & "
                     + " & ".join(vals[:2]) + f" & {mr(d)} & " + " & ".join(vals[2:]) + f" & {mr(inside, 0)} \\\\")
    lines.append("CL & 0 & 0 & -- & NA & NA & NA & NA & NA & NA \\\\")
    write("tab_ext_class.tex", lines)


def level_table():
    P = pd.read_csv(S07 / "per_level.csv")
    A = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    lines = []
    for lv in LEVELS:
        g = P[P.level == lv]
        gz, rl = g[g.method == "GCZ"].set_index("fold"), g[g.method == "GCZ-RL"].set_index("fold")
        at = A[A.level == lv].sort_values("fold")
        atl = "; ".join(f"{a.atlas_code.replace('_', ' ')} ({a.full_icp_residual_mm:.2f})" for a in at.itertuples())
        lines.append(f"{lv} & {int(gz.n_ref.iloc[0])} & {int(gz.classes.iloc[0])} & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & "
                     f"{mr(rl.macro_mae_mm - gz.macro_mae_mm)} & {mr(gz.r2p_mean_mm)} & {mr(rl.r2p_mean_mm)} & {atl} \\\\")
    write("tab_ext_level.tex", lines)


def coverage_table():
    C = pd.read_csv(S07 / "case_metrics.csv")
    C = C[(C.variant == "raw") & (C.subset == "all") & (C.method == "GCZ-RL")]
    lines = []
    for lig in REF_CLASSES + ["all classes"]:
        g = C[C.ligament == lig]
        f = g.groupby("fold")[["n_ref", "n_pred", "n_matched"]].sum()
        unref = f.n_ref - f.n_matched
        unpred = f.n_pred - f.n_matched
        w5 = g.groupby("fold").apply(lambda x: (x.ref_within_5mm_pct * x.n_ref).sum() / x.n_ref.sum(), include_groups=False)
        p5 = g.groupby("fold").apply(lambda x: (x.pred_within_5mm_pct * x.n_pred).sum() / x.n_pred.sum(), include_groups=False)
        lab = lig if lig != "all classes" else "All classes pooled$^a$"
        lines.append(f"{lab} & {int(f.n_ref.iloc[0])} & {mr(f.n_pred, 0)} & {mr(f.n_matched, 0)} & {mr(unref, 0)} & {mr(unpred, 0)} & "
                     f"{mr(w5, 1)} & {mr(p5, 1)} \\\\")
        if lig == "ITL":
            lines.append("\\midrule")
    write("tab_ext_coverage.tex", lines)


def sensitivity_table():
    S = pd.read_csv(S07 / "summary_by_fold.csv")
    rows = []
    for var, vl in (("raw", "raw location"), ("surface", "closest surface point")):
        for sub, sl in (("all", "all 68"), ("excl_boundary", "without 2 boundary locations")):
            for mode, ml in (("class", "class-specific"), ("agnostic", "class-agnostic")):
                g = S[(S.variant == var) & (S.subset == sub) & (S["mode"] == mode)]
                if g.empty:
                    continue
                gz, rl = g[g.method == "GCZ"], g[g.method == "GCZ-RL"]
                rows.append(f"{vl} & {sl} & {ml} & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & {mr(gz.r2p_mean_mm)} & {mr(rl.r2p_mean_mm)} \\\\")
    seeds = S07 / "seed_robustness.csv"
    if seeds.exists():
        sd = pd.read_csv(seeds)
        gz, rl = sd[sd.method == "GCZ"], sd[sd.method == "GCZ-RL"]
        rows.append("\\midrule")
        rows.append(f"raw location & all 68, ICP seed offsets 0--{int(sd.offset.max())} ({sd.offset.nunique()} runs $\\times$ 3 folds) & class-specific & "
                    f"{mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & {mr(gz.r2p_mean_mm)} & {mr(rl.r2p_mean_mm)} \\\\")
    write("tab_ext_sensitivity.tex", rows)


def convention_table():
    s = pd.read_csv(S08 / "convention_summary.csv")
    a = pd.read_csv(S08 / "axis_decomposition_by_class.csv")
    a = a[a.method == "GCZ-RL"].set_index("ligament")
    lines = []
    for lig in REF_CLASSES:
        t = s[(s.ligament == lig) & (s.source == "training expert annotations")].iloc[0]
        e = s[(s.ligament == lig) & (s.source == "ANSYS spring endpoints")].iloc[0]
        r = a.loc[lig]
        lines.append(f"{lig} & {t.points_per_vertebra:.1f} & {t.z_n_mean:.2f} $\\pm$ {t.z_n_sd:.2f} & {t.u_mean:.2f} & "
                     f"{e.points_per_vertebra:.1f} & {e.z_n_mean:.2f} $\\pm$ {e.z_n_sd:.2f} & {e.u_mean:.2f} & "
                     f"{r.nearest_mm:.1f} & {r.abs_dLR_mm:.1f} & {r.abs_dAP_mm:.1f} & {r.abs_dSI_mm:.1f} \\\\")
    write("tab_ext_convention.tex", lines)


if __name__ == "__main__":
    dataset_table()
    overall_table()
    class_table()
    level_table()
    coverage_table()
    sensitivity_table()
    convention_table()
