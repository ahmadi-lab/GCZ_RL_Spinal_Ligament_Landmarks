"""Error-analysis figure from the per-landmark diagnosis tables (diagnose.py).

(a, b) change of error against the length of the applied correction, per landmark, for GCZ-RL and GCZ-RL2 on the
       Expert-Annotated Dataset (a) and the Experimental Dataset (b); (c) harmful and helpful corrections by class on both
       datasets (GCZ-RL, GCZ-RL2); (d) dominant axis of the remaining deviation on the Experimental Dataset by class.
Usage: python diag_figure.py <A_gczrl.csv> <A_gczrl2.csv> <B_gczrl.csv> <B_gczrl2.csv>
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import gczrl2 as g2

sys.path.insert(0, str(g2.REPO / "paper"))
import figstyle as fs  # noqa: E402

FIG = g2.OUT2 / "figures"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def main(a1, a2, b1, b2):
    fs.setup()
    plt = fs.plt
    A1, A2, B1, B2 = (pd.read_csv(p) for p in (a1, a2, b1, b2))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, (d1, d2), title in ((axs[0, 0], (A1, A2), "Expert-Annotated Dataset"), (axs[0, 1], (B1, B2), "Experimental Dataset")):
        cols1 = [fs.CLASS[l] for l in d1.ligament]
        ax.scatter(d1.correction_mm, d1.change_mm, s=9, marker="o", c=cols1, alpha=0.85, edgecolors="black", linewidths=0.2, zorder=3)
        ax.scatter(d2.correction_mm, d2.change_mm, s=16, marker="D", facecolors="none", edgecolors=[fs.CLASS[l] for l in d2.ligament],
                   linewidths=0.7, zorder=2)
        ax.axhline(0, color=fs.INK, lw=0.6)
        ax.set_xlabel("Applied correction (mm)")
        ax.set_ylabel("Error change (mm; < 0: improved)")
        fs.ygrid(ax)
        fs.panel(ax, "a" if title.startswith("Expert") else "b", title)
    from matplotlib.lines import Line2D
    leg = axs[0, 0].legend(handles=[Line2D([], [], ls="", marker="o", color="#777777", mec="black", mew=0.3, label="GCZ-RL"),
                                    Line2D([], [], ls="", marker="D", mfc="none", mec="#777777", mew=0.8, label="GCZ-RL2")],
                           fontsize=6, loc="lower left")
    axs[0, 0].add_artist(leg)
    axs[0, 0].legend(handles=[Line2D([], [], ls="", marker="s", color=fs.CLASS[l], label=l) for l in CLASSES], fontsize=5.6, ncol=2,
                     loc="upper right", title="class", title_fontsize=5.8)
    ax = axs[1, 0]
    x = np.arange(len(CLASSES))
    for k, (d, lab, col, ds) in enumerate(((A1, "GCZ-RL, Expert-Annotated", "#e3241b", "A"), (A2, "GCZ-RL2, Expert-Annotated", "#7a2a8c", "A"),
                                           (B1, "GCZ-RL, Experimental", "#f08a84", "B"), (B2, "GCZ-RL2, Experimental", "#b98bc4", "B"))):
        n = d.groupby("ligament").size().reindex(CLASSES)
        harm = d[d["class"] == "harmful"].groupby("ligament").size().reindex(CLASSES).fillna(0) / n * 100
        imp = d[d["class"] == "improved"].groupby("ligament").size().reindex(CLASSES).fillna(0) / n * 100
        xs = x + (k - 1.5) * 0.2
        ax.bar(xs, imp, width=0.18, color=col, label=lab)
        ax.bar(xs, -harm, width=0.18, color=col, hatch="////", edgecolor="white", lw=0.2)
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("% of landmarks: improved (up) / harmful (down)")
    ax.set_ylim(-62, 108)
    ax.legend(fontsize=5.4, ncol=2, loc="upper left")
    fs.ygrid(ax)
    fs.panel(ax, "c", "Helpful and harmful corrections")
    ax = axs[1, 1]
    t = B1.groupby("ligament")[["abs_LR", "abs_AP", "abs_SI"]].mean().reindex(CLASSES)
    for k, (c, lab, col) in enumerate((("abs_LR", "left-right", "#3d76c4"), ("abs_AP", "antero-posterior", "#999999"), ("abs_SI", "superior-inferior", "#333333"))):
        ax.bar(x + (k - 1) * 0.26, t[c], width=0.24, color=col, label=lab)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Mean absolute component (mm)")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "d", "Remaining deviation of GCZ-RL, Experimental")
    fig.tight_layout()
    fs.save(fig, FIG, "fig_error_analysis")


if __name__ == "__main__":
    main(*sys.argv[1:5])
