"""B05 - LaTeX tables of the revised ANSYS candidate-landmark analysis (outputs of b01-b03 only).
Values over folds are mean (minimum-maximum) of the three frozen folds, which share the specimen."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LEVELS, OUT
from a10_tables import mr, num, write

B1, B2, B3 = OUT / "b01_revised", OUT / "b02_score", OUT / "b03_leakage"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL"]


def dataset_table():
    r = pd.read_csv(B1 / "reference_revised.csv")
    qc = {q["vertebra"]: q for q in json.loads((OUT / "a01_audit" / "mesh_qc.json").read_text())}
    lines = []
    for lv in LEVELS:
        g = r[r.Vertebra == lv]
        cls = ", ".join(f"{l} {int((g.Ligament == l).sum())}" for l in CLASSES if (g.Ligament == l).any())
        o = qc[lv]["outer"]
        d = g.displacement_from_spring_endpoint_mm
        lines.append(f"{lv} & {o['vertices']:,} & {len(g)} & {cls} & {d.mean():.1f} ({d.min():.1f}--{d.max():.1f}) \\\\".replace(",", "{,}", 1))
    d = r.displacement_from_spring_endpoint_mm
    lines.append("\\midrule")
    lines.append(f"Total & & {len(r)} & " + ", ".join(f"{l} {int((r.Ligament == l).sum())}" for l in CLASSES)
                 + f" & {d.mean():.1f} ({d.min():.1f}--{d.max():.1f}) \\\\")
    write("tab_ext_dataset.tex", lines)


def overall_table():
    S = pd.read_csv(B2 / "summary_by_fold.csv")
    cls = S[(S.subset == "all") & (S.offset == 0) & (S["mode"] == "class")]
    agn = S[(S.subset == "all") & (S.offset == 0) & (S["mode"] == "agnostic")]
    rows = [("Matched distance, macro over classes (mm)", "macro_mae_mm", cls, 2),
            ("Matched distance, mean of pairs (mm)", "pooled_mean_mm", cls, 2),
            ("Matched distance, median of pairs (mm)", "pooled_median_mm", cls, 2),
            ("Matched distance, SD of pairs (mm)", "pooled_sd_mm", cls, 2),
            ("Matched distance, IQR of pairs (mm)", "pooled_iqr_mm", cls, 2),
            ("Matched distance, RMSE of pairs (mm)", "pooled_rmse_mm", cls, 2),
            ("Pass@2 mm (\\%)", "pass2_case_avg_pct", cls, 1), ("Pass@3 mm (\\%)", "pass3_case_avg_pct", cls, 1),
            ("Pass@5 mm (\\%)", "pass5_case_avg_pct", cls, 1),
            ("Candidates within 5 mm of a prediction (\\%)", "ref_within_5mm_pct", cls, 1),
            ("Predictions within 5 mm of a candidate (\\%)", "pred_within_5mm_pct", cls, 1),
            ("Candidate to prediction, R$\\to$P (mm)", "r2p_mean_mm", cls, 2), ("Prediction to candidate, P$\\to$R (mm)", "p2r_mean_mm", cls, 2),
            ("Symmetric distance (mm)", "symmetric_mm", cls, 2),
            ("Class-agnostic matched distance (mm)", "macro_mae_mm", agn, 2), ("Class-agnostic R$\\to$P (mm)", "r2p_mean_mm", agn, 2)]
    lines = [f"{lab} & " + " & ".join(mr(df[df.method == m][key], d) for m in METHODS) + " \\\\" for lab, key, df, d in rows]
    g, r = cls[cls.method == "GCZ"].set_index("fold").macro_mae_mm, cls[cls.method == "GCZ-RL"].set_index("fold").macro_mae_mm
    lines.append(f"GCZ-RL minus GCZ, macro (mm); relative (\\%) & \\multicolumn{{3}}{{c}}{{{mr(r - g)}; {mr(100 * (r - g) / g, 1)}}} \\\\")
    n = cls[cls.method == "GCZ-RL"].iloc[0]
    lines.append("\\midrule")
    lines.append(f"Vertebra--class cases; candidates; matched pairs & \\multicolumn{{3}}{{c}}{{{int(n.cases)}; {int(n.n_ref)}; {int(n.n_matched)} per fold}} \\\\")
    write("tab_ext_overall.tex", lines)


def class_table():
    C = pd.read_csv(B2 / "case_metrics.csv")
    C = C[(C.subset == "all") & (C.offset == 0) & (C["mode"] == "class")]
    lines = []
    for lig in CLASSES:
        g = C[C.ligament == lig]
        one = g[(g.method == "GCZ") & (g.fold == "fold_held_S01")]
        gz = g[g.method == "GCZ"].groupby("fold").mae_mm.mean()
        rl = g[g.method == "GCZ-RL"].groupby("fold").mae_mm.mean()
        gzm = g[g.method == "GCZ"].groupby("fold").median_mm.mean()
        rlm = g[g.method == "GCZ-RL"].groupby("fold").median_mm.mean()
        p5 = g[g.method == "GCZ-RL"].groupby("fold").pass5_pct.mean()
        lines.append(f"{lig} & {int(one.n_ref.sum())} & {one.level.nunique()} & {mr(gz)} & {mr(rl)} & {mr(rl - gz)} & "
                     f"{mr(gzm)} & {mr(rlm)} & {mr(p5, 1)} \\\\")
    write("tab_ext_class.tex", lines)


def level_table():
    P = pd.read_csv(B2 / "per_level.csv")
    A = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    lines = []
    for lv in LEVELS:
        g = P[P.level == lv]
        gz, rl = g[g.method == "GCZ"].set_index("fold"), g[g.method == "GCZ-RL"].set_index("fold")
        at = A[A.level == lv].sort_values("fold")
        atl = "; ".join(f"{a.atlas_code.replace('_', ' ')} ({a.full_icp_residual_mm:.2f})" for a in at.itertuples())
        lines.append(f"{lv} & {int(gz.n_ref.iloc[0])} & {int(gz.classes.iloc[0])} & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & "
                     f"{mr(rl.macro_mae_mm - gz.macro_mae_mm)} & {mr(rl.pass5_case_avg_pct, 1)} & {atl} \\\\")
    write("tab_ext_level.tex", lines)


def sensitivity_table():
    S = pd.read_csv(B2 / "summary_by_fold.csv")
    rows = []
    for sub, sl, n in (("all", "all candidates", 69), ("excl_rule_disagreement", "without the 8 disputed classes", 61), ("excl_linked", "without the linked L3-X17", 68)):
        for mode, ml in (("class", "class-specific"), ("agnostic", "class-agnostic")):
            g = S[(S.subset == sub) & (S.offset == 0) & (S["mode"] == mode)]
            gz, rl = g[g.method == "GCZ"], g[g.method == "GCZ-RL"]
            rows.append(f"{sl} ({n}) & {ml} & {mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & {mr(gz.r2p_mean_mm)} & {mr(rl.r2p_mean_mm)} \\\\")
    g = S[(S.subset == "all") & (S["mode"] == "class")]
    gz, rl = g[g.method == "GCZ"], g[g.method == "GCZ-RL"]
    rows.append("\\midrule")
    rows.append(f"all candidates, ICP seed offsets 0--{int(g.offset.max())} ({g.offset.nunique()} runs $\\times$ 3 folds) & class-specific & "
                f"{mr(gz.macro_mae_mm)} & {mr(rl.macro_mae_mm)} & {mr(gz.r2p_mean_mm)} & {mr(rl.r2p_mean_mm)} \\\\")
    write("tab_ext_sensitivity.tex", rows)


def independence_table():
    comb = pd.read_csv(B3 / "candidate_error_vs_proximity.csv")
    u = comb.drop_duplicates("CandidateID")
    lines = []
    for lig in CLASSES + ["All"]:
        g = comb if lig == "All" else comb[comb.ProposedLigament == lig]
        gu = u if lig == "All" else u[u.ProposedLigament == lig]
        lab = "\\textbf{All}" if lig == "All" else lig
        lines.append(f"{lab} & {len(gu)} & {g['GCZ'].mean():.2f} & {g['GCZ-RL'].mean():.2f} & {g.atlas_transfer_proximity_mm.mean():.2f} & "
                     f"{gu.closest_registered_expert_mm.mean():.2f} & {gu.mean_registered_expert_mm.mean():.2f} \\\\")
        if lig == "CL":
            lines.append("\\midrule")
    reg = pd.read_csv(B3 / "registration_accuracy.csv")
    lines.append("\\midrule")
    for kind, lab in (("GCZ atlas (fold alignment)", "Registration, GCZ atlas alignment (15)"), ("same-level registration", "Registration, same-level training vertebrae (14)")):
        x = reg[reg.kind == kind].symmetric_surface_distance_mm
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{lab}}} & \\multicolumn{{3}}{{l}}{{{x.mean():.2f} ({x.min():.2f}--{x.max():.2f})}} \\\\")
    write("tab_ext_independence.tex", lines)


def supp_tables():
    r = pd.read_csv(B1 / "reference_revised.csv")
    lines = [f"{c.CandidateID} & {c.ObjectId}/{c.Endpoint} & {c.X_mm:.1f} & {c.Y_mm:.1f} & {c.Z_mm:.1f} & {c.Ligament} & {c.Part if isinstance(c.Part, str) else ''} & "
             f"{c.Side if isinstance(c.Side, str) else ''} & {c.position_rule_class} & {c.displacement_from_spring_endpoint_mm:.1f} \\\\" for c in r.itertuples()]
    write("tab_s_locations.tex", lines)
    S = pd.read_csv(B2 / "summary_by_fold.csv")
    S0 = S[(S.subset == "all") & (S.offset == 0)]
    lines = []
    for mode, ml in (("class", "class-specific"), ("agnostic", "class-agnostic")):
        for fold in ("fold_held_S01", "fold_held_S02", "fold_held_S03"):
            for m in METHODS:
                g = S0[(S0["mode"] == mode) & (S0.fold == fold) & (S0.method == m)].iloc[0]
                lines.append(f"{ml} & {fold.replace('fold_held_', 'held-out ')} & {m} & {num(g.macro_mae_mm, 2)} & {num(g.pass2_case_avg_pct, 1)} & "
                             f"{num(g.pass3_case_avg_pct, 1)} & {num(g.pass5_case_avg_pct, 1)} & {num(g.r2p_mean_mm, 2)} & {num(g.p2r_mean_mm, 2)} & {num(g.ref_within_5mm_pct, 1)} \\\\")
        if mode == "class":
            lines.append("\\midrule")
    write("tab_s_folds.tex", lines)
    g = S[(S.subset == "all") & (S["mode"] == "class")]
    lines = []
    for k, h in g.groupby("offset"):
        lines.append(f"{int(k)} & {mr(h[h.method == 'GCZ'].macro_mae_mm)} & {mr(h[h.method == 'GCZ'].r2p_mean_mm)} & "
                     f"{mr(h[h.method == 'GCZ-RL'].macro_mae_mm)} & {mr(h[h.method == 'GCZ-RL'].r2p_mean_mm)} \\\\")
    write("tab_s_seeds.tex", lines)
    reg = pd.read_csv(B3 / "registration_accuracy.csv")
    lines = []
    for kind, lab in (("GCZ atlas (fold alignment)", "GCZ atlas"), ("same-level registration", "same level")):
        for g in reg[reg.kind == kind].sort_values(["level", "fold", "source"]).itertuples():
            fold = g.fold.replace("fold_held_", "held-out ") if isinstance(g.fold, str) else ""
            lines.append(f"{lab} & {g.level} & {fold} & {g.source.replace('_', ' ')} & {g.residual_mm:.2f} & {g.symmetric_surface_distance_mm:.2f} \\\\")
        if kind.startswith("GCZ"):
            lines.append("\\midrule")
    write("tab_s_registration.tex", lines)
    comp = pd.read_csv(B2 / "posthoc_deviation_components_summary.csv").set_index(["method", "ligament"])
    pos = pd.read_csv(B2 / "posthoc_normalized_positions.csv")
    u = pos.groupby(["source", "ligament"]).u_lateral.mean()
    lines = []
    for lig in CLASSES:
        a, b = comp.loc[("GCZ", lig)], comp.loc[("GCZ-RL", lig)]
        lines.append(f"{lig} & {a.distance_mm:.2f} & {a.abs_LR_mm:.2f} & {a.abs_AP_mm:.2f} & {a.abs_SI_mm:.2f} & "
                     f"{b.distance_mm:.2f} & {b.abs_LR_mm:.2f} & {b.abs_AP_mm:.2f} & {b.abs_SI_mm:.2f} & "
                     f"{u[('candidate', lig)]:.2f} & {u[('GCZ-RL', lig)]:.2f} \\\\")
    write("tab_s_components.tex", lines)


if __name__ == "__main__":
    dataset_table()
    overall_table()
    class_table()
    level_table()
    sensitivity_table()
    independence_table()
    supp_tables()
