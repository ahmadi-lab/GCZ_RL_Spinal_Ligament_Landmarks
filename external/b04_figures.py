"""B04 - Figures of the revised ANSYS candidate-landmark analysis (outputs of b01-b03 only).

fig_ansys_candidates   the 69 candidates on L1-L5 (class colors), counts by class and level, and the two
                       non-error quantities: registration accuracy and expert proximity
fig_ansys_qualitative  candidates, GCZ, GCZ-RL on L3 in the fold with the median GCZ-RL error
fig_ansys_quantitative per class and per level (all folds), error distribution, Pass@2/3/5
fig_ansys_independence model error against expert proximity, the three measures by class, paired change,
                       sensitivity
fig_audit_old_vs_revised  internal audit only (not in the manuscript): per-class error against the old
                       spring-endpoint reference and against the revised candidates
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import BASE, FINAL, MS_DIR, LEVELS, OUT, out_dir

sys.path.insert(0, str(BASE / "paper"))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from a09_figures import merged, mesh, render_t  # noqa: E402

FIG = out_dir("figures_revised")
DATA = out_dir("figures_revised/data")
B1, B2, B3 = OUT / "b01_revised", OUT / "b02_score", OUT / "b03_leakage"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
FOLD_MARK = {"fold_held_S01": "o", "fold_held_S02": "s", "fold_held_S03": "^"}
FOLD_LABEL = {"fold_held_S01": "fold S01", "fold_held_S02": "fold S02", "fold_held_S03": "fold S03"}
MCOL = {"GCZ": fs.METHOD["GCZ"], "GCZ + projection": "#8C8C8C", "GCZ-RL": fs.METHOD["GCZ-RL"]}


def ref():
    return pd.read_csv(B1 / "reference_revised.csv")


def fig_candidates():
    r = ref()
    v, f = merged()
    layers = [{"kind": "spheres", "points": r[r.ProposedLigament == l][["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": fs.CLASS[l], "size": 24}
              for l in CLASSES if (r.ProposedLigament == l).any()]
    imgs = {vw: render_t(v, f, vw, layers, zoom=1.05, size=(1500, 2100), opacity=0.55) for vw in ("posterior", "left")}
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.3], height_ratios=[1, 1], wspace=0.32, hspace=0.6)
    for i, vw in enumerate(("posterior", "left")):
        ax = fig.add_subplot(gs[:, i])
        fs.show(ax, imgs[vw])
        fs.panel(ax, "ab"[i], fs.VIEW_TITLE[vw])
    ax = fig.add_subplot(gs[0, 2])
    tab = r.groupby(["Vertebra", "ProposedLigament"]).size().unstack(fill_value=0).reindex(index=LEVELS, columns=CLASSES, fill_value=0)
    bottom = np.zeros(len(LEVELS))
    for l in CLASSES:
        ax.bar(LEVELS, tab[l], bottom=bottom, color=fs.CLASS[l], label=f"{l} ({int(tab[l].sum())})", width=0.7)
        bottom += tab[l].to_numpy()
    ax.set_ylabel("Candidates")
    ax.legend(fontsize=5.6, ncol=2, loc="upper left", frameon=False, handlelength=0.8, columnspacing=0.6)
    ax.set_ylim(0, 31)
    fs.panel(ax, "c", "69 candidates by level and class")
    ax = fig.add_subplot(gs[1, 2])
    reg = pd.read_csv(B3 / "registration_accuracy.csv")
    prox = pd.read_csv(B3 / "candidate_error_vs_proximity.csv").drop_duplicates("CandidateID")
    data = [reg[reg.kind == "same-level registration"].symmetric_surface_distance_mm, reg[reg.kind == "GCZ atlas (fold alignment)"].symmetric_surface_distance_mm,
            prox.closest_registered_expert_mm]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, medianprops=dict(color=fs.INK))
    for patch in bp["boxes"]:
        patch.set_facecolor("#e6e6e6")
    ax.set_yticks([1, 2, 3], ["registration,\nsame level", "registration,\nGCZ atlas", "expert\nproximity"], fontsize=6)
    ax.set_xlabel("mm (proximity: closest registered expert; not a prediction error)", fontsize=6)
    fs.panel(ax, "d", "Registration and expert proximity")
    r.to_csv(DATA / "fig_ansys_candidates_points.csv", index=False)
    fs.save(fig, FIG, "fig_ansys_candidates")


def median_fold():
    s = pd.read_csv(B2 / "summary_by_fold.csv")
    s = s[(s.subset == "all") & (s.offset == 0) & (s["mode"] == "class") & (s.method == "GCZ-RL")].sort_values("macro_mae_mm")
    return s.fold.iloc[1]


def fig_qualitative(level="L3"):
    fold = median_fold()
    r = ref()
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    v, f = mesh(level)
    rr = r[r.Vertebra == level]
    rp = rr[["X_mm", "Y_mm", "Z_mm"]].to_numpy()
    panels = {"Revised candidate landmarks": [{"kind": "spheres", "points": rr[rr.ProposedLigament == l][["X_mm", "Y_mm", "Z_mm"]].to_numpy(),
                                               "color": fs.CLASS[l], "size": 34} for l in CLASSES if (rr.ProposedLigament == l).any()]}
    for m, kind in (("GCZ", "cubes"), ("GCZ-RL", "spheres")):
        g = pr[(pr.fold == fold) & (pr.method == m) & (pr.level == level)]
        panels[m] = [{"kind": "spheres", "points": rp, "color": fs.EXPERT, "size": 20},
                     {"kind": kind, "points": g[["x", "y", "z"]].to_numpy(), "color": fs.METHOD[m], "size": 18, "edge": 2.0}]
        g.to_csv(DATA / f"fig_ansys_qualitative_{m.replace('-', '')}.csv", index=False)
    views = ("posterior", "left")
    imgs = {(j, vw): render_t(v, f, vw, lay, zoom=1.15, size=(1600, 1200), opacity=0.6)
            for j, lay in enumerate(panels.values()) for vw in views}
    # rows sized to the cropped renderings, so that the figure carries no empty bands
    hr = [max(imgs[(j, vw)].shape[0] / imgs[(j, vw)].shape[1] for j in range(3)) for vw in views]
    left, right, top, bottom, wsp, hsp = 0.005, 0.995, 0.89, 0.085, 0.03, 0.08
    w_ax = 7.2 * (right - left) / (3 + 2 * wsp)
    height = w_ax * sum(hr) * (1 + hsp / 2) / (top - bottom)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, height), gridspec_kw={"height_ratios": hr})
    for j, (name, lay) in enumerate(panels.items()):
        for i, vw in enumerate(views):
            fs.show(axs[i, j], imgs[(j, vw)])
            if i == 0:
                fs.panel(axs[i, j], "abc"[j], name)
            axs[i, j].text(0.02, 0.02, fs.VIEW_TITLE[vw], transform=axs[i, j].transAxes, fontsize=6, color=fs.MUTED)
    h = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4.5, label=l) for l in CLASSES]
    h += [Line2D([], [], ls="", marker="o", color=fs.EXPERT, markersize=4.5, label="candidate"),
          Line2D([], [], ls="", marker="s", color=fs.METHOD["GCZ"], markersize=4.5, label="GCZ"),
          Line2D([], [], ls="", marker="o", color=fs.METHOD["GCZ-RL"], markersize=4.5, label="GCZ-RL")]
    fig.legend(handles=h, loc="lower center", ncol=10, fontsize=6.1, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.8)
    fig.text(0.5, 0.975, f"ANSYS L3, {FOLD_LABEL[fold]} (median GCZ-RL error of the three folds); provisional classes",
             ha="center", fontsize=6.5, color=fs.MUTED)
    fig.subplots_adjust(left=left, right=right, wspace=wsp, hspace=hsp, bottom=bottom, top=top)
    rr.to_csv(DATA / "fig_ansys_qualitative_candidates.csv", index=False)
    fs.save(fig, FIG, "fig_ansys_qualitative")
    return fold


def fig_quantitative():
    pc = pd.read_csv(B2 / "per_class.csv")
    pl = pd.read_csv(B2 / "per_level.csv")
    pairs = pd.read_csv(B2 / "matched_pairs.csv")
    S = pd.read_csv(B2 / "summary_by_fold.csv")
    S = S[(S.subset == "all") & (S.offset == 0) & (S["mode"] == "class")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    for ax, df, key, xs, lab, title in ((axs[0, 0], pc, "ligament", CLASSES, "Matched distance (mm)", "By class"),
                                        (axs[0, 1], pl, "level", LEVELS, "Macro matched distance (mm)", "By vertebra")):
        x = np.arange(len(xs))
        col = "mae_mm" if key == "ligament" else "macro_mae_mm"
        for k, m in enumerate(["GCZ", "GCZ-RL"]):
            for fold in FOLD_MARK:
                g = df[(df.method == m) & (df.fold == fold)].set_index(key).reindex(xs)
                ax.scatter(x + (k - 0.5) * 0.28 + (list(FOLD_MARK).index(fold) - 1) * 0.07, g[col], marker=FOLD_MARK[fold],
                           s=14, color=MCOL[m], edgecolors="white", linewidths=0.3, zorder=3)
        n = df[(df.method == "GCZ") & (df.fold == "fold_held_S01")].set_index(key).reindex(xs).n_ref
        ax.set_xticks(x, [f"{a}\n(n={int(b)})" for a, b in zip(xs, n)], fontsize=6.3)
        ax.set_ylabel(lab)
        ax.axhline(5, color=fs.NEUTRAL, ls=(0, (3, 2)), lw=0.6)
        fs.ygrid(ax)
        fs.panel(ax, "a" if key == "ligament" else "b", title)
    ax = axs[1, 0]
    bins = np.arange(0, 22.5, 1.0)
    for m in ("GCZ", "GCZ-RL"):
        e = pairs[pairs.method == m].distance_mm
        ax.hist(e, bins=bins, histtype="step", lw=1.1, color=MCOL[m], label=m)
    for th in (2, 3, 5):
        ax.axvline(th, color=fs.NEUTRAL, lw=0.5, ls=(0, (2, 2)))
    ax.set_xlabel("Matched distance, all folds (mm)")
    ax.set_ylabel("Matched pairs")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "c", "Error distribution (69 candidates x 3 folds)")
    ax = axs[1, 1]
    labels = ["Pass@2", "Pass@3", "Pass@5", "Ref. ≤5 mm", "Pred. ≤5 mm"]
    keys = ["pass2_case_avg_pct", "pass3_case_avg_pct", "pass5_case_avg_pct", "ref_within_5mm_pct", "pred_within_5mm_pct"]
    x = np.arange(len(labels))
    for k, m in enumerate(["GCZ", "GCZ + projection", "GCZ-RL"]):
        g = S[S.method == m]
        mean, lo, hi = g[keys].mean().to_numpy(), g[keys].min().to_numpy(), g[keys].max().to_numpy()
        ax.bar(x + (k - 1) * 0.26, mean, width=0.24, color=MCOL[m], label=m, edgecolor="white", lw=0.4)
        ax.errorbar(x + (k - 1) * 0.26, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=fs.INK, elinewidth=0.5, capsize=1.5)
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("%  (bar: mean of folds; line: range)")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "d", "Pass rates and coverage")
    h = [Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK]
    h += [Line2D([], [], ls="", marker="o", color=MCOL[m], markersize=4, label=m) for m in ("GCZ", "GCZ-RL")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pairs.to_csv(DATA / "fig_ansys_quantitative_pairs.csv", index=False)
    fs.save(fig, FIG, "fig_ansys_quantitative")


def fig_independence():
    comb = pd.read_csv(B3 / "candidate_error_vs_proximity.csv")
    pdiff = pd.read_csv(B2 / "paired_differences.csv")
    S = pd.read_csv(B2 / "summary_by_fold.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    ax = axs[0, 0]
    for l in CLASSES:
        g = comb[comb.ProposedLigament == l]
        ax.scatter(g.closest_registered_expert_mm, g["GCZ-RL"], s=10, color=fs.CLASS[l], edgecolors="white", linewidths=0.3, label=l)
    lim = max(comb.closest_registered_expert_mm.max(), comb["GCZ-RL"].max()) + 1
    ax.plot([0, lim], [0, lim], color=fs.NEUTRAL, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("Expert proximity: closest registered annotation (mm)")
    ax.set_ylabel("GCZ-RL model error (mm)")
    ax.legend(fontsize=5.6, ncol=2, loc="upper left")
    fs.panel(ax, "a", "Model error versus expert proximity")
    ax = axs[0, 1]
    cu = comb.drop_duplicates("CandidateID").groupby("ProposedLigament").closest_registered_expert_mm.mean().reindex(CLASSES)
    at = comb.groupby("ProposedLigament").atlas_transfer_proximity_mm.mean().reindex(CLASSES)
    er = comb.groupby("ProposedLigament")["GCZ-RL"].mean().reindex(CLASSES)
    x = np.arange(len(CLASSES))
    for k, (vals, lab, col) in enumerate(((er, "GCZ-RL model error", fs.METHOD["GCZ-RL"]), (at, "proximity to GCZ atlas transfer", "#9e9e9e"),
                                          (cu, "proximity to closest registered expert", "#4d4d4d"))):
        ax.bar(x + (k - 1) * 0.26, vals, width=0.24, color=col, label=lab)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Mean distance (mm)")
    ax.set_ylim(0, 10.5)
    ax.legend(fontsize=5.8, loc="upper left", frameon=False)
    fs.ygrid(ax)
    fs.panel(ax, "b", "Model error and expert proximity by class")
    ax = axs[1, 0]
    for fold in FOLD_MARK:
        g = pdiff[pdiff.fold == fold]
        ax.scatter(g["mae_mm__GCZ"], g["delta_mae_mm_RL_minus_GCZ"], c=[fs.CLASS[l] for l in g.ligament], marker=FOLD_MARK[fold],
                   s=14, edgecolors="white", linewidths=0.3)
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xlabel("GCZ matched distance (mm)")
    ax.set_ylabel("GCZ-RL minus GCZ (mm)")
    ax.legend(handles=[Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK],
              fontsize=6, loc="lower right")
    fs.ygrid(ax)
    fs.panel(ax, "c", "Paired change per vertebra-class case")
    ax = axs[1, 1]
    rows = []
    for sub, lab in (("all", "all 69 candidates"), ("excl_rule_disagreement", "without 8 disputed classes"), ("excl_linked", "without linked L3-X17")):
        for mode, ml in (("class", "class"), ("agnostic", "class-agnostic")):
            for m in ("GCZ", "GCZ-RL"):
                g = S[(S.subset == sub) & (S.offset == 0) & (S["mode"] == mode) & (S.method == m)]
                if len(g):
                    rows.append({"setting": f"{lab}, {ml}", "method": m, "mean": g.macro_mae_mm.mean(), "min": g.macro_mae_mm.min(), "max": g.macro_mae_mm.max()})
    for m in ("GCZ", "GCZ-RL"):
        g = S[(S.subset == "all") & (S["mode"] == "class") & (S.method == m)]
        rows.append({"setting": f"ICP seed offsets 0-{int(g.offset.max())}, class", "method": m, "mean": g.macro_mae_mm.mean(), "min": g.macro_mae_mm.min(), "max": g.macro_mae_mm.max()})
    R = pd.DataFrame(rows)
    settings = list(dict.fromkeys(R.setting))
    y = np.arange(len(settings))
    for k, m in enumerate(("GCZ", "GCZ-RL")):
        g = R[R.method == m].set_index("setting").reindex(settings)
        ax.errorbar(g["mean"], y + (k - 0.5) * 0.25, xerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt=fs.MARKER[m], color=MCOL[m],
                    ms=4, elinewidth=0.6, capsize=1.5, label=m)
    ax.set_yticks(y, settings, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Macro matched distance (mm)")
    ax.legend(fontsize=6)
    fs.panel(ax, "d", "Sensitivity (marker: mean; line: range)")
    fig.tight_layout()
    comb.to_csv(DATA / "fig_ansys_independence_points.csv", index=False)
    R.to_csv(DATA / "fig_ansys_independence_sensitivity.csv", index=False)
    fs.save(fig, FIG, "fig_ansys_independence")


def fig_audit():
    old = pd.read_csv(OUT / "a07_score" / "per_class.csv")
    new = pd.read_csv(B2 / "per_class.csv")
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    x = np.arange(len(CLASSES))
    for k, (df, lab, hatch) in enumerate(((old, "old: spring endpoints (68)", "//"), (new, "revised: candidates (69)", ""))):
        for j, m in enumerate(("GCZ", "GCZ-RL")):
            v = df[df.method == m].groupby("ligament").mae_mm.mean().reindex(CLASSES)
            ax.bar(x + (2 * k + j - 1.5) * 0.2, v, width=0.19, color=MCOL[m], hatch=hatch, edgecolor="white", lw=0.3, label=f"{m}, {lab}")
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Matched distance (mm), mean of folds")
    ax.legend(fontsize=5.8, ncol=2)
    fs.ygrid(ax)
    ax.set_title("INTERNAL AUDIT ONLY - old versus revised ANSYS reference (not for the manuscript)", fontsize=7)
    fs.save(fig, FIG, "fig_audit_old_vs_revised")


def fig_s_review():
    """Supplementary review figure: the 69 candidates on each vertebra in three orthogonal projections of the
    reconstructed outer surface, numbered as in the candidate table and colored by provisional class."""
    r = ref()
    fig, axs = plt.subplots(5, 3, figsize=(7.2, 10.6))
    for i, lv in enumerate(LEVELS):
        v, _ = mesh(lv)
        sel = r[r.Vertebra == lv]
        for j, (a, b, name) in enumerate([(0, 2, "posterior (x left, z up)"), (1, 2, "left lateral (y posterior, z up)"),
                                          (0, 1, "axial (x left, y posterior)")]):
            ax = axs[i, j]
            ax.scatter(v[::4, a], v[::4, b], s=0.15, c="#c8c8c8", alpha=0.35, linewidths=0, rasterized=True)
            for c in sel.itertuples():
                p = (c.X_mm, c.Y_mm, c.Z_mm)
                ax.scatter(p[a], p[b], s=14, color=fs.CLASS[c.ProposedLigament], edgecolors="white", linewidths=0.3, zorder=3)
                ax.annotate(c.CandidateID.split("-")[1], (p[a], p[b]), fontsize=4.6, xytext=(1.5, 1.5), textcoords="offset points", zorder=4)
            ax.set_aspect("equal")
            ax.set_title(f"{lv}: {name}", fontsize=6.5)
            ax.tick_params(labelsize=5)
            if j == 0:
                ax.invert_xaxis()   # posterior view: patient's left on the viewer's left
    h = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4, label=l) for l in CLASSES]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=6.3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fs.save(fig, FIG, "fig_s_candidates_review")


if __name__ == "__main__":
    fs.setup()
    which = sys.argv[1:] or ["candidates", "qualitative", "quantitative", "independence", "audit", "review"]
    for w in which:
        print(w, {"candidates": fig_candidates, "qualitative": fig_qualitative, "quantitative": fig_quantitative,
                  "independence": fig_independence, "audit": fig_audit, "review": fig_s_review}[w]())
