"""LaTeX table rows of the validation analyses (paper/validation_sensitivity.py must have been run).

Main text: tab_val_class_points.tex, tab_val_subject_class.tex, tab_val_sensitivity.tex
Supplement: tab_s_val_et_seeds.tex, tab_s_val_icp_fixed.tex, tab_s_val_atlas.tex, tab_s_val_mesh.tex,
            tab_s_val_class_stats.tex, tab_s_val_failures.tex
Outputs: paper/outputs/validation/tables/ (rows only; the table environments are in the manuscript)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V = HERE / "outputs" / "validation"
OUT = V / "tables"
L = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
M = ["GCZ", "GCZ-RL", "SLD"]


def n(x, d=3):
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")


def bold_min(vals, d=3, lower=True):
    r = [round(v, d) for v in vals]
    best = min(r) if lower else max(r)
    return [("\\textbf{" + n(v, d) + "}") if round(v, d) == best else n(v, d) for v in vals]


DISPLAY = {"Vertex subsampling 50%": "Vertex removal, 50\\% of the vertices", "Vertex subsampling 25%": "Vertex removal, 75\\% of the vertices"}


def label(cfg):
    """Display name of a mesh configuration (LaTeX-safe; subsampling to 50/25 % = removal of 50/75 % of the vertices)."""
    return DISPLAY.get(cfg, cfg.replace("%", "\\%"))


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def class_points():
    c = pd.read_csv(V / "primary_per_class.csv").set_index(["method", "ligament"])
    cons = pd.read_csv(V / "primary_class_consistency.csv").set_index("ligament")
    lines = []
    for lig in L:
        r = {m: c.loc[(m, lig)] for m in M}
        mae = bold_min([r[m].mae_mm for m in M])
        med = bold_min([r[m].median_mm for m in M])
        iqr = [f"{r[m].q1_mm:.2f}--{r[m].q3_mm:.2f}" for m in M]
        p5 = bold_min([r[m].pass5_case_avg_pct for m in M], 1, lower=False)
        k = cons.loc[lig]
        lines.append(f"{lig} & {int(r['GCZ'].cases)} & {int(r['GCZ'].reference_points)} & {int(r['GCZ-RL'].matched_points)} & {int(r['SLD'].matched_points)} & "
                     + " & ".join(mae) + " & " + " & ".join(f"{a} ({b})" for a, b in zip(med, iqr)) + " & " + " & ".join(p5)
                     + f" & {int(k.subjects_GCZRL_lower_than_GCZ)}/{int(k.subjects_equal_GCZ)}/{int(k.subjects_GCZRL_higher_than_GCZ)} \\\\")
    write("tab_val_class_points.tex", lines)


def subject_class():
    s = pd.read_csv(V / "primary_per_subject_class.csv").set_index(["method", "subject", "ligament"])
    lines = []
    for lig in L:
        for i, subj in enumerate(("S01", "S02", "S03")):
            r = {m: s.loc[(m, subj, lig)] for m in M}
            mae = bold_min([r[m].mae_mm for m in M])
            p5 = bold_min([r[m].pass5_case_avg_pct for m in M], 1, lower=False)
            d = r["GCZ-RL"].mae_mm - r["GCZ"].mae_mm
            lines.append(f"{lig if i == 0 else ''} & {subj} & {int(r['GCZ'].cases)} & " + " & ".join(mae) + " & " + " & ".join(p5)
                         + f" & {n(d)} \\\\")
        if lig != L[-1]:
            lines.append("\\addlinespace[2pt]")
    write("tab_val_subject_class.tex", lines)


def sensitivity():
    f = pd.read_csv(V / "sensitivity_summary.csv")
    short = {"Extra Trees random states (10 offsets)": ("Extra Trees random states", "A"),
             "Full-ICP seed with the archived atlas (10 offsets)": ("Full-ICP seed, archived atlas", "T"),
             "Atlas drawn at random from all admissible atlases (10 000 draws)": ("Atlas drawn from all admissible atlases$^{a}$", "T"),
             "Mesh perturbations of the held-out vertebra, archived atlas (15 runs)": ("Mesh perturbations, archived atlas", "T"),
             "Mesh perturbations of the held-out vertebra, atlas selected again (15 runs)": ("Mesh perturbations, atlas selected again", "T"),
             "Complete recomputation of the registrations (10 ICP seed offsets)": ("Complete recomputation, ICP seeds$^{b}$", "C")}
    order = list(short)
    lines = []
    for fam in order:
        r = f[f.family == fam].iloc[0]
        lab, kind = short[fam]
        runs = f"{int(r.runs):,}".replace(",", "\\,")
        const = r.GCZ_max - r.GCZ_min < 1e-9          # GCZ does not depend on the Extra Trees seeds
        g = n(r.GCZ_mean) if const else f"{n(r.GCZ_mean)} $\\pm$ {n(r.GCZ_sd)}"
        g_rng = "--" if const else f"{n(r.GCZ_min)}--{n(r.GCZ_max)}"
        frac = lambda a, b: f"{int(a):,}/{int(b):,}".replace(",", "\\,")  # noqa: E731
        r_rng = f"{n(r.GCZRL_min)}--{n(r.GCZRL_max)}"
        if fam.startswith("Atlas drawn"):          # 2.5th to 97.5th percentile of the draws
            a = json.loads((V / "atlas_sweep_summary.json").read_text())
            g_rng = f"{n(a['draw_GCZ_p2_5'])}--{n(a['draw_GCZ_p97_5'])}"
            r_rng = f"{n(a['draw_GCZRL_p2_5'])}--{n(a['draw_GCZRL_p97_5'])}"
        lines.append(f"{lab} & {kind} & {runs} & {g} & {g_rng} & {n(r.GCZRL_mean)} $\\pm$ {n(r.GCZRL_sd)} & {r_rng} & "
                     f"{frac(r.runs_GCZRL_below_GCZ, r.runs)} & {frac(r.subject_runs_GCZRL_below_GCZ, r.subject_runs)} & {frac(r.runs_GCZRL_below_SLD, r.runs)} \\\\")
    write("tab_val_sensitivity.tex", lines)


def supp():
    et = pd.read_csv(V / "et_seeds.csv")
    lines = []
    for _, r in et.iterrows():
        dev = "identical" if r.offset == 0 and r.max_dev_vs_archived_mm < 1e-9 else ("" if pd.isna(r.max_dev_vs_archived_mm) else f"{r.max_dev_vs_archived_mm:.1e}")
        ext = "--" if pd.isna(r.max_dev_vs_extension_run_mm) else ("identical" if r.max_dev_vs_extension_run_mm < 1e-9 else f"{r.max_dev_vs_extension_run_mm:.1e}")
        chg = "archived" if dev == "identical" else f"{int(r.changed_case_classes_of_98)}/98, {r.max_case_class_change_mm:.2f}"
        lines.append(f"{int(r.offset)} & {n(r.macro_mae_mm)} & {r.pass5_case_avg_pct:.1f} & {n(r.subject_S01)} & {n(r.subject_S02)} & {n(r.subject_S03)} & "
                     f"{n(r.class_ITL)} & {chg} & {ext} \\\\")
    write("tab_s_val_et_seeds.tex", lines)
    fx = pd.read_csv(V / "icp_seeds_fixed_atlas.csv")
    lines = []
    for _, r in fx.iterrows():
        dev = ("archived" if max(r.max_dev_GCZ_vs_archived_mm, r.max_dev_GCZRL_vs_archived_mm) < 1e-9
               else f"{int(r.changed_case_classes_of_196)}/196, {r.max_case_class_change_mm:.2f}")
        lines.append(f"{int(r.offset)} & {n(r.GCZ_mm)} & {n(r.GCZRL_mm)} & {100 * (r.GCZ_mm - r.GCZRL_mm) / r.GCZ_mm:.1f} & "
                     + " & ".join(f"{n(r[f'GCZ_{s}'])}/{n(r[f'GCZRL_{s}'])}" for s in ("S01", "S02", "S03")) + f" & {dev} \\\\")
    write("tab_s_val_icp_fixed.tex", lines)
    a = pd.read_csv(V / "atlas_sweep_per_vertebra.csv")
    w = pd.read_csv(V / "atlas_sweep_vertebra.csv")
    lines = []
    for _, r in a.iterrows():
        q = w[w.case == r.case]
        ar = q[q.archived_atlas].iloc[0]
        q1 = q[q.quick_rank == 1].iloc[0]
        lines.append(f"{r.case.replace('_', ' ')} & {int(r.atlases)} & {ar.atlas.replace('_', ' ')} & {q1.atlas.replace('_', ' ')} & "
                     f"{n(r.GCZ_mean)} & {n(r.GCZ_min)}--{n(r.GCZ_max)} & {n(r.GCZRL_mean)} & {n(r.GCZRL_min)}--{n(r.GCZRL_max)} & "
                     f"{int(r.pairs_GCZRL_lower)}/{int(r.atlases)} \\\\")
    write("tab_s_val_atlas.tex", lines)
    me = pd.read_csv(V / "mesh_sensitivity_summary.csv")
    lines = []
    for rule in ("archived atlas", "atlas selected again"):
        lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{rule.capitalize()}}}}} \\\\")
        for _, r in me[me.atlas_rule == rule].iterrows():
            rngs = lambda lo, hi: "--" if r.repetitions == 1 else f"{n(lo)}--{n(hi)}"  # noqa: E731
            lines.append(f"{label(r.configuration)} & {int(r.repetitions)} & {r.mean_vertex_shift_mm:.2f} & {r.atlas_changed_mean:.1f} & {n(r.GCZ_mean)} & "
                         f"{n(r.GCZRL_mean)} & {rngs(r.GCZRL_min, r.GCZRL_max)} & {int(r.runs_GCZRL_below_GCZ)}/{int(r.repetitions)} & "
                         f"{int(r.subject_runs_GCZRL_below_GCZ)}/{int(r.subject_runs)} \\\\")
    write("tab_s_val_mesh.tex", lines)
    po = pd.read_csv(V / "mesh_registration_pose.csv")
    mc = pd.read_csv(V / "mesh_sensitivity_case_class.csv")
    mc = mc[mc.atlas_rule == "archived atlas"].groupby(["configuration", "repetition", "case", "method"]).mae_mm.mean().unstack("method").reset_index()
    po = po.merge(mc, on=["configuration", "repetition", "case"])
    order = ["STL surface file", "Vertex subsampling 50%", "Vertex subsampling 25%", "Gaussian vertex noise 0.25 mm",
             "Gaussian vertex noise 0.5 mm", "Taubin smoothing, 10 iterations", "Taubin smoothing, 30 iterations"]   # MESH_CONFIGS order
    lines = []
    for cfg in order:
        q = po[po.configuration == cfg]
        ch, un = q[q.registration_changed], q[~q.registration_changed]
        f = lambda x, col: n(x[col].mean()) if len(x) else "--"  # noqa: E731
        rot = f"{ch.rotation_change_deg.median():.0f}" if len(ch) else "--"
        lines.append(f"{label(cfg)} & {len(q)} & {len(ch)} & {rot} & {f(un, 'residual_to_original_surface_mm')} & {f(ch, 'residual_to_original_surface_mm')} & "
                     f"{f(un, 'GCZ')} & {f(ch, 'GCZ')} & {f(un, 'GCZ-RL')} & {f(ch, 'GCZ-RL')} \\\\")
    ch, un = po[po.registration_changed], po[~po.registration_changed]
    lines.append("\\midrule")
    lines.append(f"All perturbations & {len(po)} & {len(ch)} & {ch.rotation_change_deg.median():.0f} & {n(un.residual_to_original_surface_mm.mean())} & "
                 f"{n(ch.residual_to_original_surface_mm.mean())} & {n(un.GCZ.mean())} & {n(ch.GCZ.mean())} & {n(un['GCZ-RL'].mean())} & {n(ch['GCZ-RL'].mean())} \\\\")
    write("tab_s_val_pose.tex", lines)
    st = pd.read_csv(V / "class_subject_statistics.csv")
    lines = []
    for comp in ("GCZ-RL minus GCZ", "GCZ-RL minus SLD"):
        lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{comp}}}}} \\\\")
        for _, r in st[st.comparison == comp].iterrows():
            t = "--" if r.sd_mm == 0 else f"{n(r.t95_df2_low_mm, 2)} to {n(r.t95_df2_high_mm, 2)}"
            p = "--" if r.sd_mm == 0 and r.mean_mm == 0 else f"{r.exact_sign_flip_p:.2f}"
            lines.append(f"{r.ligament} & {n(r.S01_mm)} & {n(r.S02_mm)} & {n(r.S03_mm)} & {n(r.mean_mm)} & {t} & {p} & "
                         f"{n(r.hier_boot_low_mm, 2)} to {n(r.hier_boot_high_mm, 2)} & {int(r.subjects_lower)}/{int(r.subjects_equal)}/{3 - int(r.subjects_lower) - int(r.subjects_equal)} \\\\")
    write("tab_s_val_class_stats.tex", lines)
    cw = pd.read_csv(V / "primary_case_comparison.csv")
    det = cw[cw.outcome == "deteriorated"].sort_values("GCZRL_minus_GCZ_mm", ascending=False)
    lines = []
    for _, r in det.iterrows():
        lines.append(f"{r.case.replace('_', ' ')} & {r.ligament} & {n(r.GCZ)} & {n(r['GCZ-RL'])} & {n(r.SLD)} & {n(r.GCZRL_minus_GCZ_mm)} & "
                     f"{r.alpha:g} & {r.mean_correction_mm:.2f} & {r.atlas.replace('_', ' ')}{'' if r.same_level_atlas else '$^{*}$'} \\\\")
    write("tab_s_val_failures.tex", lines)


if __name__ == "__main__":
    for f in (class_points, subject_class):
        f()
    if (V / "sensitivity_summary.csv").exists():
        sensitivity()
        supp()
    print(sorted(p.name for p in OUT.glob("*.tex")))
