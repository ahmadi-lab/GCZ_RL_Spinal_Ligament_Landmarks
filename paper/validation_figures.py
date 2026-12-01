"""Figures of the validation analyses (paper/validation_sensitivity.py must have been run).

fig_validation_classes      seven classes: MAE and Pass@5 per class and subject, case-level GCZ vs GCZ-RL,
                            subject-by-class differences (primary evaluation, archived registrations)
fig_validation_sensitivity  macro-averaged MAE of GCZ and GCZ-RL over every run of every sensitivity family, and the
                            GCZ-RL minus GCZ difference of every held-out vertebra with every admissible atlas
Outputs: paper/outputs/validation/figures/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

HERE = Path(__file__).resolve().parent
V = HERE / "outputs" / "validation"
OUTF = V / "figures"
L = fs.LIGAMENTS
M = ["GCZ", "GCZ-RL", "SLD"]
SUBJ = ["S01", "S02", "S03"]


def fig_classes():
    plt = fs.plt
    cls = pd.read_csv(V / "primary_per_class.csv")
    sub = pd.read_csv(V / "primary_per_subject_class.csv")
    cw = pd.read_csv(V / "primary_case_comparison.csv")
    diff = pd.read_csv(V / "primary_subject_class_differences.csv")
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], hspace=0.42, wspace=0.28)
    off = {"GCZ": -0.24, "GCZ-RL": 0.0, "SLD": 0.24}
    for row, (col, sub_col, lab, letter) in enumerate((("mae_mm", "mae_mm", "MAE (mm)", "a"),
                                                       ("pass5_case_avg_pct", "pass5_case_avg_pct", "Pass@5 (%)", "b"))):
        ax = fig.add_subplot(gs[row, 0])
        for m in M:
            c = cls[cls.method == m].set_index("ligament").reindex(L)
            x = np.arange(len(L)) + off[m]
            for i, lig in enumerate(L):
                s = sub[(sub.method == m) & (sub.ligament == lig)][sub_col].to_numpy()
                ax.scatter(np.full(len(s), x[i]), s, s=7, marker=fs.MARKER[m], facecolor="white",
                           edgecolor=fs.METHOD[m], linewidth=0.6, zorder=2)
            ax.scatter(x, c[col], s=26, marker=fs.MARKER[m], color=fs.METHOD[m], zorder=3, label=m)
        ax.set_xticks(range(len(L)))
        ax.set_xticklabels(L)
        ax.set_ylabel(lab)
        if col == "mae_mm":
            ax.set_ylim(0, None)
            ax.legend(ncol=3, loc="upper left", handletextpad=0.2, columnspacing=1.0)
            fs.panel(ax, letter, "MAE by class (filled: all vertebrae; open: each subject)")
        else:
            ax.set_ylim(-4, 104)          # S01 ITL with GCZ: 0 %
            fs.panel(ax, letter, "Pass@5 by class")
        fs.ygrid(ax)
    # (c) case level
    ax = fig.add_subplot(gs[0, 1])
    lim = 1.05 * max(cw.GCZ.max(), cw["GCZ-RL"].max())
    ax.plot([0, lim], [0, lim], color=fs.NEUTRAL, linewidth=0.6, zorder=1)
    for lig in L:
        q = cw[cw.ligament == lig]
        ax.scatter(q.GCZ, q["GCZ-RL"], s=10, color=fs.CLASS[lig], edgecolor="white", linewidth=0.3, label=lig, zorder=2)
    n = cw.outcome.value_counts()
    ax.text(0.03, 0.97, f"lower with GCZ-RL: {n.get('improved', 0)}\nunchanged: {n.get('unchanged', 0)}\nhigher: {n.get('deteriorated', 0)}",
            transform=ax.transAxes, va="top", fontsize=6.5, color=fs.MUTED)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("GCZ error (mm)")
    ax.set_ylabel("GCZ-RL error (mm)")
    ax.legend(ncol=2, loc="lower right", fontsize=6, handletextpad=0.1, columnspacing=0.6, markerscale=1.2)
    fs.panel(ax, "c", "Case-level errors (98 cases)")
    # (d) subject x class differences
    ax = fig.add_subplot(gs[1, 1])
    mat = diff.pivot(index="subject", columns="ligament", values="GCZRL_minus_GCZ_mm").reindex(index=SUBJ, columns=L)
    from matplotlib.colors import TwoSlopeNorm
    im = ax.imshow(np.clip(mat.to_numpy(), -1.0, 1.0), cmap="RdBu_r", norm=TwoSlopeNorm(0, -1.0, 1.0), aspect="auto")
    for i in range(3):
        for j in range(len(L)):
            val = mat.iloc[i, j]
            ax.text(j, i, "0" if abs(val) < 5e-4 else (f"{val:.3f}" if abs(val) < 0.005 else f"{val:.2f}"), ha="center", va="center", fontsize=5.8,
                    color="white" if abs(val) > 0.7 else fs.INK)
    ax.set_xticks(range(len(L)))
    ax.set_xticklabels(L)
    ax.set_yticks(range(3))
    ax.set_yticklabels(SUBJ)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["≤−1", "0", "≥1"])
    cb.set_label("GCZ-RL minus GCZ (mm)", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    fs.panel(ax, "d", "Paired difference by subject and class")
    return fs.save(fig, OUTF, "fig_validation_classes")


def fig_sensitivity():
    plt = fs.plt
    fam = pd.read_csv(V / "sensitivity_summary.csv")
    et = pd.read_csv(V / "et_seeds.csv")
    ic = pd.read_csv(HERE / "outputs" / "icp_seed_sensitivity" / "summary.csv")
    fx = pd.read_csv(V / "icp_seeds_fixed_atlas.csv")
    dr = pd.read_csv(V / "atlas_sweep_random_assignment_draws.csv")
    me = pd.read_csv(V / "mesh_sensitivity_case_class.csv")
    av = pd.read_csv(V / "atlas_sweep_vertebra.csv")
    sld = float(pd.read_csv(HERE.parent / "part2_patient_loso_14" / "outputs" / "table_P2_2_overall.csv").set_index("method").loc["SLD", "MAE_mm"])
    arch = {"GCZ": 2.879, "GCZ-RL": 2.150, "SLD": sld}

    def mesh_runs(rule):
        x = me[me.atlas_rule == rule]
        out = {"GCZ": [], "GCZ-RL": []}
        for _, g in x.groupby(["configuration", "repetition"]):
            for m in out:
                out[m].append(g[g.method == m].groupby("ligament").mae_mm.mean().mean())
        return out

    m1, m2 = mesh_runs("archived atlas"), mesh_runs("atlas selected again")
    rows = [("Extra Trees random states\n(archived registrations; 10 runs)", [2.879] * len(et), et.macro_mae_mm),
            ("Full ICP seed, archived atlas\n(frozen models; 10 runs)", fx.GCZ_mm, fx.GCZRL_mm),
            ("Mesh perturbations, archived atlas\n(frozen models; 15 runs)", m1["GCZ"], m1["GCZ-RL"]),
            ("Mesh perturbations, atlas selected again\n(frozen models; 15 runs)", m2["GCZ"], m2["GCZ-RL"]),
            ("Complete recomputation, ICP seeds\n(models retrained; 10 runs)", ic.GCZ_mm, ic.GCZRL_mm),
            ("Atlas drawn from all admissible atlases\n(frozen models; 10 000 draws)", dr.GCZ_mm, dr.GCZRL_mm)]
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(0)
    for i, (lab, g, r) in enumerate(rows):
        y = len(rows) - 1 - i
        g, r = np.asarray(g, float), np.asarray(r, float)
        if len(r) > 100:
            for vals, m, dy in ((g, "GCZ", 0.17), (r, "GCZ-RL", -0.17)):
                p = np.percentile(vals, [2.5, 25, 50, 75, 97.5])
                ax.plot([p[0], p[4]], [y + dy] * 2, color=fs.METHOD[m], linewidth=0.8)
                ax.plot([p[1], p[3]], [y + dy] * 2, color=fs.METHOD[m], linewidth=3.2, solid_capstyle="butt")
                ax.scatter([p[2]], [y + dy], s=14, marker=fs.MARKER[m], color="white", edgecolor=fs.METHOD[m], linewidth=0.8, zorder=3)
        else:
            for vals, m, dy in ((g, "GCZ", 0.17), (r, "GCZ-RL", -0.17)):
                jit = rng.uniform(-0.07, 0.07, len(vals))
                ax.scatter(vals, y + dy + jit, s=9, marker=fs.MARKER[m], color=fs.METHOD[m], alpha=0.8, linewidth=0, zorder=3)
    for m, ls in (("GCZ", ":"), ("GCZ-RL", ":"), ("SLD", "--")):
        ax.axvline(arch[m], color=fs.METHOD[m], linestyle=ls, linewidth=0.7, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.3)
    ax.set_xlabel("Macro-averaged MAE (mm)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=fs.MARKER[m], color=fs.METHOD[m], linestyle="", markersize=4, label=m) for m in ("GCZ", "GCZ-RL")]
    h += [Line2D([], [], color=fs.METHOD["SLD"], linestyle="--", linewidth=0.7, label=f"SLD ({sld:.3f} mm)"),
          Line2D([], [], color=fs.MUTED, linestyle=":", linewidth=0.7, label="archived run")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=4, fontsize=6, handletextpad=0.2, columnspacing=0.8)
    ax.xaxis.grid(True, color=fs.GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fs.panel(ax, "a", "", x=-0.02)
    # (b) every target with every admissible atlas
    ax = fig.add_subplot(gs[0, 1])
    order = sorted(av.case.unique())
    for i, c in enumerate(order):
        q = av[av.case == c]
        y = len(order) - 1 - i
        jit = rng.uniform(-0.18, 0.18, len(q))
        col = [fs.METHOD["GCZ-RL"] if d < -1e-9 else fs.NEUTRAL for d in q["diff"]]
        ax.scatter(q["diff"], y + jit, s=8, c=col, linewidth=0, zorder=3)
        a = q[q.archived_atlas]
        ax.scatter(a["diff"], [y] * len(a), s=30, marker="D", facecolor="none", edgecolor=fs.INK, linewidth=0.7, zorder=4)
    ax.axvline(0, color=fs.INK, linewidth=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([c.replace("_", " ") for c in order][::-1], fontsize=6.3)
    ax.set_xlabel("GCZ-RL minus GCZ (mm), per atlas")
    n_low = int((av["diff"] < -1e-9).sum())
    ax.set_title(f"(b) {n_low} of {len(av)} target-atlas pairs lower with GCZ-RL", loc="left", fontsize=8, fontweight="bold", x=-0.02, pad=4)
    ax.xaxis.grid(True, color=fs.GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=30, marker="D", facecolor="none", edgecolor=fs.INK, linewidth=0.7, label="archived atlas")
    ax.legend(loc="lower left", fontsize=6)
    return fs.save(fig, OUTF, "fig_validation_sensitivity")


if __name__ == "__main__":
    fs.setup()
    for f in (fig_classes, fig_sensitivity):
        print([p.name for p in f()])
