"""C04b - Figures of the Experimental Dataset, drawn from the unified scoring (c02, metric code of the Expert-Annotated
Dataset evaluation) and the independence analysis (b03). Final comparison structure (29 November 2026): Original GCZ and
GCZ-RL only; SLD could not be evaluated consistently across the seven classes on this dataset and is not drawn (its run
records are kept in the SLD archive, external/outputs/c19_sld_slicer and c21_sld_full).

fig_experimental_candidates    the 69 candidate landmarks, counts, registration accuracy and expert proximity (b04 layout)
fig_experimental_qualitative   candidates, GCZ, and GCZ-RL on L3, median fold
fig_experimental_quantitative  per class and per vertebra (all folds), matched-distance distribution, Pass@2/3/5
fig_experimental_independence  model error against expert proximity, the three measures by class, paired change, sensitivity
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT
import b04_figures as b4  # noqa: E402  (rendering helpers and the candidate figure)
from b04_figures import CLASSES, DATA, FIG, FOLD_LABEL, FOLD_MARK, fs, plt, Line2D, mesh, render_t, ref  # noqa: E402

C2, B3 = OUT / "c02_score", OUT / "b03_leakage"
MCOL = {"GCZ": fs.METHOD["GCZ"], "GCZ + projection": "#8C8C8C", "GCZ-RL": fs.METHOD["GCZ-RL"], "SLD": fs.METHOD["SLD"]}
LEVELS = ["L1", "L2", "L3", "L4", "L5"]


def candidates():
    orig = b4.fs.save
    b4.fs.save = lambda fig, out, stem, vector=True: orig(fig, out, stem.replace("fig_ansys_", "fig_experimental_"), vector)
    try:
        b4.fig_candidates()
    finally:
        b4.fs.save = orig


def median_fold():
    s = pd.read_csv(C2 / "summary.csv")
    s = s[(s.subset == "all") & (s.method == "GCZ-RL")].sort_values("macro_mae_mm")
    return s.fold.iloc[1]


def qualitative(level="L3"):
    fold = median_fold()
    r = ref()
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    v, f = mesh(level)
    rr = r[r.Vertebra == level]
    rp = rr[["X_mm", "Y_mm", "Z_mm"]].to_numpy()
    panels = {"Candidate landmarks": [{"kind": "spheres", "points": rr[rr.ProposedLigament == l][["X_mm", "Y_mm", "Z_mm"]].to_numpy(),
                                       "color": fs.CLASS[l], "size": 34} for l in CLASSES if (rr.ProposedLigament == l).any()]}
    for m, kind, src in (("GCZ", "cubes", pr[(pr.fold == fold) & (pr.method == "GCZ")]), ("GCZ-RL", "spheres", pr[(pr.fold == fold) & (pr.method == "GCZ-RL")])):
        g = src[src.level == level]
        panels[m] = [{"kind": "spheres", "points": rp, "color": fs.EXPERT, "size": 20},
                     {"kind": kind, "points": g[["x", "y", "z"]].to_numpy(), "color": fs.METHOD[m], "size": 18, "edge": 2.0}]
        g.to_csv(DATA / f"fig_experimental_qualitative_{m.replace('-', '')}.csv", index=False)
    old = DATA / "fig_experimental_qualitative_SLD.csv"           # not drawn any more; kept in the SLD archive
    if old.exists():
        old.rename(old.with_name("archived_" + old.name))
    nc = len(panels)
    views = ("posterior", "left")
    imgs = {(j, vw): render_t(v, f, vw, lay, zoom=1.15, size=(1600, 1200), opacity=0.6) for j, lay in enumerate(panels.values()) for vw in views}
    hr = [max(imgs[(j, vw)].shape[0] / imgs[(j, vw)].shape[1] for j in range(nc)) for vw in views]
    left, right, top, bottom, wsp, hsp = 0.005, 0.995, 0.88, 0.10, 0.03, 0.08
    w_ax = 7.2 * (right - left) / (nc + (nc - 1) * wsp)
    height = w_ax * sum(hr) * (1 + hsp / 2) / (top - bottom)
    fig, axs = plt.subplots(2, nc, figsize=(7.2, height), gridspec_kw={"height_ratios": hr})
    for j, name in enumerate(panels):
        for i, vw in enumerate(views):
            fs.show(axs[i, j], imgs[(j, vw)])
            if i == 0:
                fs.panel(axs[i, j], "abc"[j], name)
            axs[i, j].text(0.02, 0.02, fs.VIEW_TITLE[vw], transform=axs[i, j].transAxes, fontsize=5.5, color=fs.MUTED)
    h = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4.5, label=l) for l in CLASSES]
    h += [Line2D([], [], ls="", marker="o", color=fs.EXPERT, markersize=4.5, label="candidate"),
          Line2D([], [], ls="", marker="s", color=fs.METHOD["GCZ"], markersize=4.5, label="GCZ"),
          Line2D([], [], ls="", marker="o", color=fs.METHOD["GCZ-RL"], markersize=4.5, label="GCZ-RL")]
    fig.legend(handles=h, loc="lower center", ncol=10, fontsize=5.6, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.7)
    fig.text(0.5, 0.975, f"Experimental Dataset, L3; GCZ and GCZ-RL: {FOLD_LABEL[fold]} (median GCZ-RL error of the three folds); provisional classes",
             ha="center", fontsize=6.3, color=fs.MUTED)
    fig.subplots_adjust(left=left, right=right, wspace=wsp, hspace=hsp, bottom=bottom, top=top)
    rr.to_csv(DATA / "fig_experimental_qualitative_candidates.csv", index=False)
    fs.save(fig, FIG, "fig_experimental_qualitative")
    return fold


def quantitative():
    C = pd.read_csv(C2 / "case_metrics.csv")
    C = C[C.subset == "all"]
    PV = pd.read_csv(C2 / "per_vertebra.csv")
    D = pd.read_csv(C2 / "matched_distances.csv")
    S = pd.read_csv(C2 / "summary.csv")
    S = S[S.subset == "all"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axs[0, 0]
    x = np.arange(len(CLASSES))
    pc = C[~C.missing_prediction & C.method.isin(["GCZ", "GCZ-RL"])].groupby(["fold", "method", "ligament"]).mae_mm.mean().reset_index()
    for k, m in enumerate(["GCZ", "GCZ-RL"]):
        for fold in FOLD_MARK:
            g = pc[(pc.method == m) & (pc.fold == fold)].set_index("ligament").reindex(CLASSES)
            ax.scatter(x + (k - 0.5) * 0.28 + (list(FOLD_MARK).index(fold) - 1) * 0.07, g.mae_mm, marker=FOLD_MARK[fold], s=14, color=MCOL[m],
                       edgecolors="white", linewidths=0.3, zorder=3)
    n = C[(C.method == "GCZ") & (C.fold == "fold_held_S01")].groupby("ligament").n_ref.sum().reindex(CLASSES)
    ax.set_xticks(x, [f"{a}\n(n={int(b)})" for a, b in zip(CLASSES, n)], fontsize=6.3)
    ax.set_ylabel("Matched distance (mm)")
    ax.set_ylim(0, None)
    ax.axhline(5, color=fs.NEUTRAL, ls=(0, (3, 2)), lw=0.6)
    fs.ygrid(ax)
    fs.panel(ax, "a", "By class (GCZ, GCZ-RL)")
    ax = axs[0, 1]
    x = np.arange(len(LEVELS))
    for k, m in enumerate(["GCZ", "GCZ-RL"]):
        for fold in FOLD_MARK:
            g = PV[(PV.method == m) & (PV.fold == fold)].set_index("level").reindex(LEVELS)
            ax.scatter(x + (k - 0.5) * 0.28 + (list(FOLD_MARK).index(fold) - 1) * 0.07, g.macro_mae_mm, marker=FOLD_MARK[fold], s=14, color=MCOL[m],
                       edgecolors="white", linewidths=0.3, zorder=3)
    nv = PV[(PV.method == "GCZ") & (PV.fold == "fold_held_S01")].set_index("level").reindex(LEVELS).n_ref
    ax.set_xticks(x, [f"{a}\n(n={int(b)})" for a, b in zip(LEVELS, nv)], fontsize=6.3)
    ax.set_ylabel("Macro matched distance (mm)")
    ax.axhline(5, color=fs.NEUTRAL, ls=(0, (3, 2)), lw=0.6)
    fs.ygrid(ax)
    fs.panel(ax, "b", "By vertebra (GCZ, GCZ-RL)")
    ax = axs[1, 0]
    bins = np.arange(0, 22.5, 1.0)
    for m in ("GCZ", "GCZ-RL"):
        dd = D[(D.subset == "all") & (D.method == m)].dists.dropna()
        e = np.concatenate([np.array([float(v) for v in s.split(";")]) for s in dd if isinstance(s, str) and s])
        ax.hist(e, bins=bins, histtype="step", lw=1.1, color=MCOL[m], label=m)
    for th in (2, 3, 5):
        ax.axvline(th, color=fs.NEUTRAL, lw=0.5, ls=(0, (2, 2)))
    ax.set_xlabel("Matched distance, all folds (mm)")
    ax.set_ylabel("Matched pairs")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "c", "Matched distances (69 candidates x 3 folds)")
    ax = axs[1, 1]
    labels = ["Pass@2", "Pass@3", "Pass@5", "Cand. ≤5 mm"]
    keys = ["pass2_pct", "pass3_pct", "pass5_pct", "ref_within_5mm_pct"]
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
    fs.panel(ax, "d", "Pass rates and coverage (GCZ, GCZ-RL)")
    h = [Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK]
    h += [Line2D([], [], ls="", marker="o", color=MCOL[m], markersize=4, label=m) for m in ("GCZ", "GCZ-RL")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pc.to_csv(DATA / "fig_experimental_quantitative_by_class.csv", index=False)
    fs.save(fig, FIG, "fig_experimental_quantitative")


def independence():
    comb = pd.read_csv(B3 / "candidate_error_vs_proximity.csv")
    C = pd.read_csv(C2 / "case_metrics.csv")
    S = pd.read_csv(C2 / "summary.csv")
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
    prim = C[(C.subset == "all") & C.method.isin(["GCZ", "GCZ-RL"])]
    piv = prim.pivot_table(index=["fold", "level", "ligament"], columns="method", values="mae_mm").reset_index()
    for fold in FOLD_MARK:
        g = piv[piv.fold == fold]
        ax.scatter(g["GCZ"], g["GCZ-RL"] - g["GCZ"], c=[fs.CLASS[l] for l in g.ligament], marker=FOLD_MARK[fold], s=14, edgecolors="white", linewidths=0.3)
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xlabel("GCZ matched distance (mm)")
    ax.set_ylabel("GCZ-RL minus GCZ (mm)")
    ax.legend(handles=[Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK],
              fontsize=6, loc="lower right")
    fs.ygrid(ax)
    fs.panel(ax, "c", "Paired change per vertebra-class case")
    ax = axs[1, 1]
    rows = []
    for sub, lab in (("all", "all 69 candidates"), ("excl_rule_disagreement", "without 8 disputed classes"), ("excl_linked", "without linked L3-X17"),
                     ("excl_CL", "without 21 CL candidates"), ("all_agnostic", "all 69, class-agnostic")):
        for m in ("GCZ", "GCZ-RL"):
            g = S[(S.subset == sub) & (S.method == m)]
            rows.append({"setting": lab, "method": m, "mean": g.macro_mae_mm.mean(), "min": g.macro_mae_mm.min(), "max": g.macro_mae_mm.max()})
    for m in ("GCZ", "GCZ-RL"):
        g = S[(S.subset.isin(["all"] + [f"seed_offset_{k}" for k in range(1, 5)])) & (S.method == m)]
        rows.append({"setting": "ICP seed offsets 0-4", "method": m, "mean": g.macro_mae_mm.mean(), "min": g.macro_mae_mm.min(), "max": g.macro_mae_mm.max()})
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
    comb.to_csv(DATA / "fig_experimental_independence_points.csv", index=False)
    R.to_csv(DATA / "fig_experimental_independence_sensitivity.csv", index=False)
    fs.save(fig, FIG, "fig_experimental_independence")


if __name__ == "__main__":
    import sys
    fs.setup()
    which = sys.argv[1:] or ["candidates", "qualitative", "quantitative", "independence"]
    for w in which:
        print(w, {"candidates": candidates, "qualitative": qualitative, "quantitative": quantitative, "independence": independence}[w]())
