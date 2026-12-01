"""C05 - LaTeX table rows of the Experimental Dataset from the unified scoring (c02), the label audit (c03), and the earlier
outputs (b01, b03, a06). GCZ and GCZ-RL: mean (minimum-maximum) of the three folds, which share the specimen. Pass@d follows
the convention of the Expert-Annotated Dataset evaluation (matched pairs pooled within class, macro over classes).
Final comparison structure (29 November 2026): Original GCZ and GCZ-RL only on this dataset; SLD could not be evaluated
consistently across the seven classes and is not tabulated (its scores remain in c02_score and c21_sld_full)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LEVELS, OUT
from a10_tables import mr, num, write
import b05_tables as b5  # noqa: E402

C2, C3 = OUT / "c02_score", OUT / "c03_label_audit"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def cell(g, key, d=2):
    x = g[key].dropna()
    if not len(x):
        return "n/a"
    return mr(x, d) if len(x) > 1 else num(float(x.iloc[0]), d)


def overall():
    S = pd.read_csv(C2 / "summary.csv")
    a, agn = S[S.subset == "all"], S[S.subset == "all_agnostic"]
    rows = [("MAE, macro over classes (mm)", "macro_mae_mm", a, 2), ("Pass@2 (\\%)", "pass2_pct", a, 1), ("Pass@3 (\\%)", "pass3_pct", a, 1),
            ("Pass@5 (\\%)", "pass5_pct", a, 1), ("Matched distance, median of pairs (mm)", "pairs_median_mm", a, 2),
            ("Matched distance, SD of pairs (mm)", "pairs_sd_mm", a, 2), ("Matched distance, RMSE of pairs (mm)", "pairs_rmse_mm", a, 2),
            ("Candidate to prediction, R$\\to$P (mm)", "r2p_mean_mm", a, 2), ("Prediction to candidate, P$\\to$R (mm)", "p2r_mean_mm", a, 2),
            ("Candidates within 5 mm of a prediction (\\%)", "ref_within_5mm_pct", a, 1),
            ("Class-agnostic MAE (mm)", "macro_mae_mm", agn, 2), ("Class-agnostic R$\\to$P (mm)", "r2p_mean_mm", agn, 2)]
    M = ["GCZ", "GCZ + projection", "GCZ-RL"]
    lines = [f"{lab} & " + " & ".join(cell(df[df.method == m], key, d) for m in M) + " \\\\" for lab, key, df, d in rows]
    lines.append("\\midrule")
    lines.append("Classes with output & " + " & ".join(f"{int(a[a.method == m].classes_with_output.iloc[0])} of 7" for m in M) + " \\\\")
    lines.append("Vertebra--class cases with output & " + " & ".join(f"{int(a[a.method == m].case_classes.iloc[0] - a[a.method == m].missing_case_classes.iloc[0])} of 33" for m in M) + " \\\\")
    lines.append("Candidates scored; matched pairs & " + " & ".join(f"{int(a[a.method == m].n_ref_with_output.iloc[0])}; {int(a[a.method == m].n_matched.iloc[0])}" for m in M) + " \\\\")
    write("tab_ext_overall.tex", lines)


def by_class():
    S = pd.read_csv(C2 / "summary.csv")
    a = S[S.subset == "all"]
    r = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    lines = []
    for lig in CLASSES:
        g = r[r.ProposedLigament == lig]
        cells = []
        for key in (f"mae_{lig}", f"pass5_{lig}"):
            d = 2 if key.startswith("mae") else 1
            for m in ("GCZ", "GCZ-RL"):
                x = a[a.method == m][key].dropna()
                assert len(x) == 3, (m, key)                            # every fold has output for every class
                cells.append(mr(x, d))
        lines.append(f"{lig} & {len(g)} & {g.Vertebra.nunique()} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    cells = []
    for key, d in (("macro_mae_mm", 2), ("pass5_pct", 1)):
        for m in ("GCZ", "GCZ-RL"):
            cells.append(cell(a[a.method == m], key, d))
    lines.append(f"Macro average, 7 classes & {len(r)} & {r.Vertebra.nunique()} & " + " & ".join(cells) + " \\\\")
    write("tab_ext_class.tex", lines)


def by_level():
    P = pd.read_csv(C2 / "per_vertebra.csv")
    A = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    lines = []
    for lv in LEVELS:
        g = P[P.level == lv]
        gz, rl = g[g.method == "GCZ"].set_index("fold"), g[g.method == "GCZ-RL"].set_index("fold")
        at = A[A.level == lv].sort_values("fold")
        atl = "; ".join(f"{x.atlas_code.replace('_', ' ')} ({x.full_icp_residual_mm:.2f})" for x in at.itertuples())
        lines.append(f"{lv} & {int(gz.n_ref.iloc[0])} & {int(gz.classes.iloc[0])} & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & "
                     f"{mr(rl.macro_mae_mm - gz.macro_mae_mm)} & {mr(gz.pass5_pct, 1)} & {mr(rl.pass5_pct, 1)} & {atl} \\\\")
    write("tab_ext_level.tex", lines)


def sensitivity():
    S = pd.read_csv(C2 / "summary.csv")
    rows = []
    for sub, lab, n in (("all", "all candidates", 69), ("excl_rule_disagreement", "without the 8 disputed classes", 61),
                        ("excl_linked", "without the linked L3-X17", 68), ("excl_CL", "without the 21 CL candidates$^a$", 48),
                        ("all_agnostic", "all candidates, class-agnostic", 69)):
        g = S[S.subset == sub]
        gz, rl = g[g.method == "GCZ"], g[g.method == "GCZ-RL"]
        rows.append(f"{lab} ({n}) & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & {mr(rl.macro_mae_mm.values - gz.macro_mae_mm.values)} & "
                    f"{mr(gz.pass5_pct, 1)} & {mr(rl.pass5_pct, 1)} \\\\")
    sd = S[S.subset.isin(["all"] + [f"seed_offset_{k}" for k in range(1, 5)])]
    gz, rl = sd[sd.method == "GCZ"].sort_values(["subset", "fold"]), sd[sd.method == "GCZ-RL"].sort_values(["subset", "fold"])
    rows.append("\\midrule")
    rows.append(f"all candidates, ICP seed offsets 0--4 (5 runs $\\times$ 3 folds) & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & "
                f"{mr(rl.macro_mae_mm.values - gz.macro_mae_mm.values)} & {mr(gz.pass5_pct, 1)} & {mr(rl.pass5_pct, 1)} \\\\")
    write("tab_ext_sensitivity.tex", rows)


def supp():
    S = pd.read_csv(C2 / "summary.csv")
    lines = []
    for sub, ml in (("all", "class-specific"), ("all_agnostic", "class-agnostic")):
        g0 = S[S.subset == sub]
        for fold in ("fold_held_S01", "fold_held_S02", "fold_held_S03"):
            for m in ("GCZ", "GCZ + projection", "GCZ-RL"):
                g = g0[(g0.fold == fold) & (g0.method == m)]
                if not len(g):
                    continue
                g = g.iloc[0]
                f = "one run" if fold.startswith("none") else fold.replace("fold_held_", "held-out ")
                vals = [num(g.macro_mae_mm, 2), num(g.pass2_pct, 1), num(g.pass3_pct, 1), num(g.pass5_pct, 1), num(g.r2p_mean_mm, 2), num(g.p2r_mean_mm, 2),
                        num(g.ref_within_5mm_pct, 1)]
                vals = [v if v.lower() != "nan" else "n/a" for v in vals]
                lines.append(f"{ml} & {f} & {m} & " + " & ".join(vals) + " \\\\")
        if sub == "all":
            lines.append("\\midrule")
    write("tab_s_folds.tex", lines)
    lines = []
    for k in range(5):
        g = S[S.subset == ("all" if k == 0 else f"seed_offset_{k}")]
        gz, rl = g[g.method == "GCZ"], g[g.method == "GCZ-RL"]
        lines.append(f"{k} & {mr(gz.macro_mae_mm)} & {mr(gz.pass5_pct, 1)} & {mr(rl.macro_mae_mm)} & {mr(rl.pass5_pct, 1)} \\\\")
    write("tab_s_seeds.tex", lines)
    A = pd.read_csv(C3 / "candidate_audit.csv")
    ex = pd.read_csv(C3 / "expert_points_training.csv")
    ex["d_art"] = np.where(ex.ligament == "CL", np.where(ex.part == "S", ex.d_cranial_neighbor_mm, ex.d_caudal_neighbor_mm),
                           ex[["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1))
    A["d_art"] = np.where(A.ligament == "CL", A.d_articulating_neighbor_mm, A[["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1))
    lines = []
    for lig in CLASSES:
        g, e = A[A.ligament == lig], ex[ex.ligament == lig]
        side = g.side_consistent.dropna()
        sd = f"{int(side.sum())} of {len(side)}" if len(side) else "--"
        dg, de = g.d_art.dropna(), e.d_art.dropna()
        lines.append(f"{lig} & {len(g)} & {sd} & {int(g.all_in_expert_range.sum())} of {len(g)} & {dg.median():.1f} ({dg.min():.1f}--{dg.max():.1f}) & "
                     f"{len(de)} & {de.median():.1f} ({de.quantile(.05):.1f}--{de.quantile(.95):.1f}) \\\\")
    write("tab_s_label_audit.tex", lines)


if __name__ == "__main__":
    b5.dataset_table()
    overall()
    by_class()
    by_level()
    sensitivity()
    b5.independence_table()
    b5.supp_tables()      # candidate list, registration, components (its fold and seed tables are replaced below)
    supp()                # fold, seed, and label-audit tables with the unified metric definitions
