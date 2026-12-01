"""Figures of the extension experiments of the residual correction, drawn only from the evaluation CSVs. GCZ-RL2 is the
internal label of the combination defined by the pre-specified rule (shown as "Pre-specified combination"); it is not a
proposed method. Only fig_s_extensions is used in the manuscript (Supplementary Section S22); the two archive_ figures
record the extension round and are not part of the paper.

archive_fig_dataset_comparison_with_extensions  Panel A Expert-Annotated Dataset, Panel B Experimental Dataset: Original GCZ, GCZ-RL (Extra Trees),
                         GCZ-RL2, and SLD by class and macro average (MAE, Pass@5); method colors and class order as before
fig_s_extensions         outer-fold macro MAE and Pass@5 of every family on the Expert-Annotated Dataset (seed 0 marker,
                         seed range line) and macro MAE of the frozen fold models on the Experimental Dataset
archive_fig_per_vertebra_with_extensions  per-vertebra macro MAE of GCZ, GCZ-RL, GCZ-RL2, and SLD on both datasets
Usage: python figures2.py <primary tag> <summary folder name>
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import gczrl2 as g2

sys.path.insert(0, str(g2.REPO / "paper"))
import figstyle as fs  # noqa: E402

OUTR = g2.OUT2
FIG = OUTR / "figures"
FIG.mkdir(exist_ok=True)
CATS = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL", "Mean"]
CLASSES = CATS[:-1]
METHODS = [("GCZ", "Original GCZ", "#3d76c4", "#0b2a8a"), ("GCZ-RL", "GCZ-RL (Extra Trees)", "#e3241b", "#e3241b"),
           ("GCZ-RL2", "GCZ-RL2", "#7a2a8c", "#5a1a6c"), ("SLD", "SLD", "#b4d4f2", "#2a6fbf")]


def panel_values(tag, summ):
    pc = pd.read_csv(OUTR / summ / "per_class.csv")
    pc = pc[pc.run == tag]
    ov = pd.read_csv(OUTR / summ / "overall.csv")
    ov = ov[ov.run == tag].set_index("method")
    A = [{"dataset": "Expert-Annotated", "method": r.method, "ligament": r.ligament, "MAE_mm": r.mae_mm, "Pass5_percent": r.pass5_pct, "lo": np.nan,
          "hi": np.nan, "plo": np.nan, "phi": np.nan, "runs": 1} for r in pc.itertuples()]
    A += [{"dataset": "Expert-Annotated", "method": m, "ligament": "Mean", "MAE_mm": ov.loc[m, "macro_mae_mm"], "Pass5_percent": ov.loc[m, "pass5_pct"],
           "lo": np.nan, "hi": np.nan, "plo": np.nan, "phi": np.nan, "runs": 1} for m in ov.index]
    S = pd.read_csv(OUTR / tag / "experimental_scores" / "summary_by_fold.csv")
    B = []
    for m, g in S.groupby("method"):
        for lig in CATS:
            k, p = ("macro_mae_mm", "pass5_pct") if lig == "Mean" else (f"mae_{lig}", f"pass5_{lig}")
            B.append({"dataset": "Experimental", "method": m, "ligament": lig, "MAE_mm": g[k].mean(), "Pass5_percent": g[p].mean(),
                      "lo": g[k].min(), "hi": g[k].max(), "plo": g[p].min(), "phi": g[p].max(), "runs": len(g)})
    return pd.DataFrame(A + B)


def draw(ax_mae, ax_pass, df, mae_ylim=12.5):
    x = np.arange(len(CATS))
    wdt = 0.2
    for ax, key, lo_k, hi_k, fmt, ylim, step in ((ax_mae, "MAE_mm", "lo", "hi", "{:.2f}", mae_ylim, 2.5), (ax_pass, "Pass5_percent", "plo", "phi", "{:.1f}", 125, 25)):
        for i, (m, _, face, text) in enumerate(METHODS):
            xs = x + (i - 1.5) * (wdt + 0.02)
            g = df[df.method == m].set_index("ligament").reindex(CATS)
            h = g[key].to_numpy(float)
            ok = ~np.isnan(h)
            ax.bar(xs[ok], h[ok], width=wdt, color=face, edgecolor="none", zorder=2)
            lo, hi = g[lo_k].to_numpy(float), g[hi_k].to_numpy(float)
            multi = (g["runs"].fillna(1).to_numpy(float) > 1) & ok
            ax.errorbar(xs[multi], h[multi], yerr=[h[multi] - lo[multi], hi[multi] - h[multi]], fmt="none", ecolor="#444444", elinewidth=0.5, capsize=1.0, zorder=3)
            top = np.where(multi, hi, h)
            for xi, v, t, good, cat in zip(xs, h, top, ok, CATS):
                if good:
                    ax.text(xi, t + ylim * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=3.9, color=text, rotation=90, zorder=4,
                            bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.85))
                else:
                    ax.text(xi, ylim * 0.012, "not available" if cat == "Mean" else "no output", ha="center", va="bottom", fontsize=3.6, color=text, rotation=90)
        ax.set_ylim(0, ylim)
        ax.set_yticks(np.arange(0, ylim + 0.1, step))
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, linestyle=(0, (4, 3)))
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax_mae.axhline(5, color=fs.INK, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax_mae.set_ylabel("MAE (mm)")
    ax_pass.set_ylabel("Pass@5 (%)")
    ax_pass.set_xticks(x, CATS, fontweight="bold")
    ax_mae.set_xticks(x, [])


def comparison(tag, summ):
    plt = fs.plt
    V = panel_values(tag, summ)
    V.to_csv(FIG / "archive_fig_dataset_comparison_with_extensions_values.csv", index=False)
    fig, ax5 = plt.subplots(5, 1, figsize=(7.0, 7.7), gridspec_kw={"hspace": 0.16, "height_ratios": [1, 1, 0.22, 1, 1]})
    ax5[2].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.05)
    top = float(np.nanmax(np.fmax(V.MAE_mm.to_numpy(float), V.hi.to_numpy(float))))
    ylim = max(12.5, float(np.ceil(top * 1.15 / 2.5) * 2.5))      # common MAE scale for both panels, every bar and label inside
    draw(ax5[0], ax5[1], V[V.dataset == "Expert-Annotated"], ylim)
    draw(ax5[3], ax5[4], V[V.dataset == "Experimental"], ylim)
    fs.panel(ax5[0], "A", "Expert-Annotated Dataset (14 lumbar vertebrae, subject-level evaluation)")
    fs.panel(ax5[3], "B", "Experimental Dataset (5 lumbar vertebrae, 69 candidate landmarks)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=f, label=l) for _, l, f, _ in METHODS] + [Line2D([], [], color=fs.INK, lw=0.9, ls=(0, (5, 3)), label="5 mm threshold"),
               Line2D([], [], color="#444444", lw=0.5, marker="_", label="range over the three folds (B)")],
               loc="upper center", ncol=6, frameon=False, fontsize=6.2, bbox_to_anchor=(0.53, 0.995))
    fig.text(0.53, 0.008, "MAE: Hungarian-matched distance within vertebra and class. Pass@5: matched pairs within 5 mm. Mean: macro average over the seven classes.",
             ha="center", va="bottom", fontsize=6.0, style="italic")
    fs.save(fig, FIG, "archive_fig_dataset_comparison_with_extensions")


DISPLAY = {"GCZ-RL2": "Pre-specified combination", "MLP": "Perceptron", "Geometry+confidence": "Geometry + confidence"}


def ablation(tags, summ, order, stem="fig_s_extensions"):
    plt = fs.plt
    ov = pd.read_csv(OUTR / summ / "overall.csv")
    expA = ov[ov.run == tags[0]].set_index("method")
    rng = ov.groupby("method")[["macro_mae_mm", "pass5_pct"]].agg(["min", "max"])
    B = pd.read_csv(OUTR / tags[0] / "experimental_scores" / "summary.csv").set_index("method")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
    y = np.arange(len(order))
    for ax, key, lab in ((axs[0], "macro_mae_mm", "Expert-Annotated: MAE (mm)"), (axs[1], "pass5_pct", "Expert-Annotated: Pass@5 (%)")):
        v = expA.reindex(order)[key]
        lo, hi = rng.reindex(order)[(key, "min")], rng.reindex(order)[(key, "max")]
        col = ["#7a2a8c" if m == "GCZ-RL2" else "#e3241b" if m == "GCZ-RL" else "#3d76c4" if m == "GCZ" else "#2a6fbf" if m == "SLD" else "#777777" for m in order]
        ax.hlines(y, lo, hi, color="#999999", lw=1.0)
        ax.scatter(v, y, c=col, s=18, zorder=3)
        ref = expA.loc["GCZ-RL", key]
        ax.axvline(ref, color="#e3241b", lw=0.6, ls=(0, (3, 2)))
        ax.set_xlabel(lab, fontsize=7)
        fs.panel(ax, "ab"[key == "pass5_pct"], "")
    v = B.reindex(order)["macro_mae_mm"]
    lo, hi = B.reindex(order)["mae_min"], B.reindex(order)["mae_max"]
    axs[2].hlines(y, lo, hi, color="#999999", lw=1.0)
    axs[2].scatter(v, y, c="#444444", s=18, zorder=3)
    for yi, (m, val) in enumerate(v.items()):
        if np.isnan(val):
            # SLD is compared on the Expert-Annotated Dataset only (final comparison structure, 29 November 2026)
            axs[2].text(0.03, yi, "SLD: Expert-Annotated Dataset only" if m == "SLD" else "n/a", fontsize=5.5, va="center",
                        transform=axs[2].get_yaxis_transform())
    axs[2].set_xlabel("Experimental: MAE (mm)", fontsize=7)
    fs.panel(axs[2], "c", "")
    axs[0].set_yticks(y, [DISPLAY.get(m, m) for m in order], fontsize=6.5)
    axs[0].invert_yaxis()
    fig.tight_layout()
    pd.DataFrame({"method": [DISPLAY.get(m, m) for m in order], "A_mae": expA.reindex(order).macro_mae_mm.values, "A_pass5": expA.reindex(order).pass5_pct.values,
                  "A_mae_min": rng.reindex(order)[("macro_mae_mm", "min")].values, "A_mae_max": rng.reindex(order)[("macro_mae_mm", "max")].values,
                  "B_mae": v.values}).to_csv(FIG / f"{stem}_values.csv", index=False)
    fs.save(fig, FIG, stem)


def per_vertebra(tag, summ):
    plt = fs.plt
    pv = pd.read_csv(OUTR / summ / "per_vertebra.csv")
    pv = pv[pv.run == tag]
    pb = pd.read_csv(OUTR / tag / "experimental_scores" / "per_vertebra.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [14, 6]})
    ms = [m for m in METHODS if m[0] != "SLD"] + [METHODS[-1]]
    cases_ = sorted(pv.case.unique())
    x = np.arange(len(cases_))
    for i, (m, lab, face, _) in enumerate(ms):
        g = pv[pv.method == m].set_index("case").reindex(cases_)
        axs[0].plot(x, g.macro_mae_mm, marker="os^D"[i], ms=3.5, lw=0.8, color=face, label=lab)
    axs[0].set_xticks(x, cases_, rotation=60, fontsize=6)
    axs[0].set_ylabel("Macro MAE (mm)")
    fs.ygrid(axs[0])
    fs.panel(axs[0], "a", "Expert-Annotated Dataset (held-out vertebrae)")
    axs[0].legend(fontsize=5.8, ncol=2)
    lv = ["L1", "L2", "L3", "L4", "L5"]
    for i, (m, lab, face, _) in enumerate(ms[:3]):
        g = pb[pb.method == m].groupby("level").macro_mae_mm.agg(["mean", "min", "max"]).reindex(lv)
        xx = np.arange(5) + (i - 1) * 0.15
        axs[1].errorbar(xx, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt="os^"[i], ms=3.5, color=face, elinewidth=0.6, capsize=1.2)
    axs[1].set_xticks(np.arange(5), lv)
    fs.ygrid(axs[1])
    fs.panel(axs[1], "b", "Experimental Dataset (fold mean, range)")
    fig.tight_layout()
    fs.save(fig, FIG, "archive_fig_per_vertebra_with_extensions")


if __name__ == "__main__":
    fs.setup()
    tag, summ = sys.argv[1], sys.argv[2]
    tags = sys.argv[3:] or [tag]
    order = ["GCZ", "GCZ-RL", "Geometry-aware", "Confidence-aware", "Geometry+confidence", "Ligament-specific", "Augmentation", "Random forest",
             "Gradient boosting", "MLP", "GCZ-RL2", "SLD"]
    comparison(tag, summ)
    ablation(tags, summ, order)
    per_vertebra(tag, summ)
