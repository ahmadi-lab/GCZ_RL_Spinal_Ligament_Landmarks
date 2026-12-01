"""C04 - Comparison figure on the two datasets, in the design of the original comparison figure (same method colors and
names, class order, MAE with the 5 mm line, Pass@5):

  Panel A  Expert-Annotated Dataset: Original GCZ, GCZ-RL, and SLD (released implementation in 3D Slicer + SlicerVMTK),
           subject-level evaluation of the 14 lumbar vertebrae (Table 5; values read from
           part2_patient_loso_14/outputs/per_vertebra_per_ligament_metrics.csv and checked against table_P2_3_per_ligament.csv)
  Panel B  Experimental Dataset: Original GCZ and GCZ-RL only (final comparison structure of 29 November 2026; SLD could not
           be evaluated consistently across the seven classes there and is not compared), the frozen fold models scored with
           the same metric code (c02); mean of the three folds, line: range over the folds

The datasets are not pooled. Writes outputs/figures_revised/fig_dataset_comparison.{pdf,svg,png} and its data CSV.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir

sys.path.insert(0, str(BASE / "paper"))
import figstyle as fs  # noqa: E402

FIG = out_dir("figures_revised")
P2 = BASE / "part2_patient_loso_14" / "outputs"   # primary outputs with the 3D Slicer + SlicerVMTK SLD
METHODS = [("GCZ", "Original GCZ", "#3d76c4", "#0b2a8a"),
           ("GCZ-RL", "GCZ-RL (Extra Trees)", "#e3241b", "#e3241b"),
           ("SLD", "SLD (Expert-Annotated Dataset)", "#b4d4f2", "#2a6fbf")]
A_METHODS, B_METHODS = ("GCZ", "GCZ-RL", "SLD"), ("GCZ", "GCZ-RL")
CATS = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL", "Mean"]


def panel_a():
    """Table 5 from the per-case metrics of the primary run: MAE and Pass@5 averaged over the vertebra-class cases of
    each class; Mean = macro average over the seven classes (the convention of Table 5)."""
    P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
    P = P[~P.missing_prediction]
    pc = P.groupby(["method", "ligament"])[["mae_mm", "pass5"]].mean()
    t = pd.read_csv(P2 / "table_P2_3_per_ligament.csv").set_index(["method", "ligament"])
    assert (pc.mae_mm.round(3) - t.MAE_mm).abs().max() < 1e-9          # identical to the stored Table 5 MAE values
    rows = [{"dataset": "Expert-Annotated", "method": m, "ligament": l, "MAE_mm": r.mae_mm, "Pass5_percent": r.pass5} for (m, l), r in pc.iterrows()]
    mac = pc.groupby("method").mean()
    rows += [{"dataset": "Expert-Annotated", "method": m, "ligament": "Mean", "MAE_mm": mac.loc[m, "mae_mm"], "Pass5_percent": mac.loc[m, "pass5"]}
             for m in A_METHODS]
    return pd.DataFrame(rows)


def panel_b():
    f = pd.read_csv(OUT / "c02_score" / "per_class_for_figure.csv")
    f = f[f.method.isin(B_METHODS)].reset_index(drop=True)
    assert set(f.method) == set(B_METHODS) and f.MAE_mm.notna().all()     # seven classes and the mean for both methods
    f.insert(0, "dataset", "Experimental")
    return f


def draw(ax_mae, ax_pass, df, ranges, methods, mae_ylim=12.5):
    x = np.arange(len(CATS))
    sel = [m for m in METHODS if m[0] in methods]
    for ax, key, fmt, ylim, step in ((ax_mae, "MAE_mm", "{:.2f}", mae_ylim, 2.5), (ax_pass, "Pass5_percent", "{:.1f}", 125, 25)):
        for i, (m, _, face, text) in enumerate(sel):
            xs = x + (i - (len(sel) - 1) / 2) * 0.285
            g = df[df.method == m].set_index("ligament").reindex(CATS)
            h = g[key].to_numpy(float)
            assert not np.isnan(h).any(), (m, key)
            ax.bar(xs, h, width=0.25, color=face, edgecolor="none", zorder=2)
            top = h.copy()
            if ranges and f"{key.split('_')[0]}_min" in g:
                lo, hi = g[f"{key.split('_')[0]}_min"].to_numpy(float), g[f"{key.split('_')[0]}_max"].to_numpy(float)
                multi = g["runs"].to_numpy(float) > 1
                ax.errorbar(xs[multi], h[multi], yerr=[h[multi] - lo[multi], hi[multi] - h[multi]], fmt="none", ecolor="#444444",
                            elinewidth=0.5, capsize=1.2, zorder=3)
                top = np.where(multi, hi, h)            # value labels above the range line
            for xi, hi_, t_ in zip(xs, h, top):
                ax.text(xi, t_ + ylim * 0.014, fmt.format(hi_), ha="center", va="bottom", fontsize=4.6, color=text, zorder=4, rotation=90,
                        bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.85))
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


def main():
    fs.setup()
    plt = fs.plt
    A, B = panel_a(), panel_b()
    pd.concat([A, B], ignore_index=True).to_csv(FIG / "data" / "fig_dataset_comparison_values.csv", index=False)
    old = FIG / "data" / "fig_dataset_comparison_sld_isolation_values.csv"      # not drawn any more; kept in the SLD archive
    if old.exists():
        old.rename(old.with_name("archived_" + old.name))
    fig, ax5 = plt.subplots(5, 1, figsize=(7.0, 7.7), gridspec_kw={"hspace": 0.16, "height_ratios": [1, 1, 0.22, 1, 1]})
    ax5[2].set_visible(False)                      # spacer between the two panels
    axs = [ax5[0], ax5[1], ax5[3], ax5[4]]
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.05)
    top = float(np.nanmax(np.concatenate([A.MAE_mm.to_numpy(float), B.MAE_mm.to_numpy(float), B.MAE_max.to_numpy(float)])))
    ylim = max(12.5, float(np.ceil(top * 1.22 / 2.5) * 2.5))       # one MAE scale for both panels; every bar and label inside
    draw(axs[0], axs[1], A, ranges=False, methods=A_METHODS, mae_ylim=ylim)
    draw(axs[2], axs[3], B, ranges=True, methods=B_METHODS, mae_ylim=ylim)
    fs.panel(axs[0], "A", "Expert-Annotated Dataset (14 lumbar vertebrae, subject-level evaluation)")
    fs.panel(axs[2], "B", "Experimental Dataset (5 lumbar vertebrae, 69 candidate landmarks; GCZ and GCZ-RL)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=face, label=lab) for _, lab, face, _ in METHODS]
               + [Line2D([], [], color=fs.INK, lw=0.9, ls=(0, (5, 3)), label="5 mm threshold"),
                  Line2D([], [], color="#444444", lw=0.5, marker="_", label="range over the three folds (B)")],
               loc="upper center", ncol=3, frameon=False, fontsize=6.4, bbox_to_anchor=(0.53, 1.005))
    fig.text(0.53, 0.008, "MAE: Hungarian-matched distance within vertebra and class. Pass@5: matched pairs within 5 mm. Mean: macro average over the seven classes.",
             ha="center", va="bottom", fontsize=6.0, style="italic")
    files = fs.save(fig, FIG, "fig_dataset_comparison")
    print(", ".join(p.name for p in files))


if __name__ == "__main__":
    main()
