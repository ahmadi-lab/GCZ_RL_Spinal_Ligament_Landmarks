"""A09 - Figures of the additional anatomical evaluation, drawn from the saved outputs only.

fig_ext_dataset      ANSYS lumbar model: surfaces, spring connections, reference locations,
                     record flow, distance of the locations to the reconstructed surface
fig_ext_qualitative  reference, GCZ and GCZ-RL on the same vertebra and camera (L3, the middle
                     level, in the fold with the median GCZ-RL macro error; all folds in the data CSV)
fig_ext_quantitative per-class and per-level errors (all folds), cumulative distribution of the
                     reference-to-prediction distances, Pass@2/3/5
fig_ext_analysis     axis components (post hoc), annotation convention (post hoc), paired change
                     per vertebra-class case, reference and seed sensitivity
Every plotted value is also written to outputs/figures/data/*.csv.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import trimesh

from common import BASE, FINAL, MS_DIR, LEVELS, OUT, out_dir

sys.path.insert(0, str(BASE / "paper"))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG = out_dir("figures")
DATA = out_dir("figures/data")
S07, S08 = OUT / "a07_score", OUT / "a08_convention_posthoc"
REF_CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL"]
FOLD_LABEL = {"fold_held_S01": "fold S01", "fold_held_S02": "fold S02", "fold_held_S03": "fold S03"}
FOLD_MARK = {"fold_held_S01": "o", "fold_held_S02": "s", "fold_held_S03": "^"}
MCOL = {"GCZ": fs.METHOD["GCZ"], "GCZ + projection": "#8C8C8C", "GCZ-RL": fs.METHOD["GCZ-RL"]}


def render_t(verts, faces, view, layers=(), zoom=1.1, size=(1400, 1400), opacity=0.45):
    """figstyle.render with a translucent bone surface: most spring locations lie up to a few
    millimetres inside the reconstructed surface and would otherwise be hidden."""
    import pyvista as pv
    m = pv.PolyData(np.asarray(verts, float), np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    pl.add_mesh(m, color=fs.BONE, smooth_shading=True, specular=0.05, ambient=0.3, opacity=opacity)
    for lay in layers:
        pts = np.atleast_2d(np.asarray(lay.get("points", np.zeros((0, 3))), float))
        if lay["kind"] == "spheres" and len(pts):
            pl.add_points(pts, color=lay["color"], point_size=lay.get("size", 14), render_points_as_spheres=True)
        elif lay["kind"] == "cubes" and len(pts):
            s = lay.get("edge", 1.8)
            pl.add_mesh(pv.PolyData(pts).glyph(geom=pv.Cube(x_length=s, y_length=s, z_length=s), scale=False, orient=False),
                        color=lay["color"])
        elif lay["kind"] == "lines":
            for a, b in lay["pairs"]:
                pl.add_mesh(pv.Line(a, b).tube(radius=lay.get("radius", 0.2)), color=lay["color"])
    vec, up = fs.VIEWS[view]
    pl.view_vector(vec, viewup=up)
    pl.camera.zoom(zoom)
    img = pl.screenshot(return_img=True)
    pl.close()
    rows, cols = np.where(img.min(axis=2) < 250)
    return img[max(rows.min() - 8, 0):rows.max() + 8, max(cols.min() - 8, 0):cols.max() + 8]


def frame():
    f = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    return np.array(f["rotation"]), np.array(f["translation_mm"])


def mesh(lv):
    R, t = frame()
    m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
    return np.asarray(m.vertices) @ R.T + t, np.asarray(m.faces)


def merged():
    vs, fs_, off = [], [], 0
    for lv in LEVELS:
        v, f = mesh(lv)
        vs.append(v)
        fs_.append(f + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs_)


# ------------------------------------------------------------------------------- dataset
def fig_dataset():
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    conn = pd.read_csv(OUT / "a01_audit" / "distinct_connections.csv")
    counts = json.loads((OUT / "a01_audit" / "counts.json").read_text())
    gaps = pd.read_csv(OUT / "a01_audit" / "surface_gaps.csv")
    xyz = {r.LocationID: np.array([r.X_mm, r.Y_mm, r.Z_mm]) for r in ref.itertuples()}
    pairs = [(xyz[a], xyz[b]) for a, b in (p.split("|") for p in conn.pair)]
    v, f = merged()
    layers = [{"kind": "lines", "pairs": pairs, "color": "#4d4d4d", "radius": 0.35}]
    for lig in REF_CLASSES:
        g = ref[ref.ProposedLigament == lig]
        layers.append({"kind": "spheres", "points": g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": fs.CLASS[lig], "size": 24})
    imgs = {vw: render_t(v, f, vw, layers, zoom=1.05, size=(1500, 2100), opacity=0.4) for vw in ("posterior", "left")}
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1.3, 1], wspace=0.15, hspace=0.75)
    for i, vw in enumerate(("posterior", "left")):
        ax = fig.add_subplot(gs[:, i])
        fs.show(ax, imgs[vw])
        fs.panel(ax, "abc"[i], fs.VIEW_TITLE[vw])
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    fs.panel(ax, "c", "Records")
    cat = counts["categories"]
    steps = [f"{counts['springs']} springs exported\n(0 suppressed)",
             f"{cat['lumbar_intervertebral']} L1–L5 intervertebral springs\n({cat['nonlumbar']} non-lumbar and {cat['lumbar_to_nonlumbar']} lumbar-to-pelvis excluded)",
             f"{counts['intervertebral_endpoints']} endpoints, {counts['distinct_connections']} distinct connections",
             f"{counts['unique_locations_exact']} distinct locations\n(L1 {counts['unique_locations_by_level']['L1']}, L2 {counts['unique_locations_by_level']['L2']}, "
             f"L3 {counts['unique_locations_by_level']['L3']}, L4 {counts['unique_locations_by_level']['L4']}, L5 {counts['unique_locations_by_level']['L5']})"]
    for k, s in enumerate(steps):
        y = 0.93 - k * 0.25
        ax.text(0.5, y, s, ha="center", va="center", fontsize=6.3, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f4f4f4", ec="#9a9a9a", lw=0.5))
        if k:
            ax.annotate("", xy=(0.5, y + 0.075), xytext=(0.5, y + 0.175), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#5f5f5f"))
    handles = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4.5, label=f"{l} ({(ref.ProposedLigament == l).sum()})")
               for l in REF_CLASSES]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=6,
              title="proposed class (unconfirmed), n locations", title_fontsize=6, handletextpad=0.2, columnspacing=0.8)
    ax = fig.add_subplot(gs[1, 2])
    bins = np.arange(0, 5.01, 0.25)
    ins = gaps[gaps.inside_outer_surface].surface_distance_mm
    outs = gaps[~gaps.inside_outer_surface].surface_distance_mm
    ax.hist([ins, outs], bins=bins, stacked=True, color=["#7a7a7a", "#c9c9c9"], label=[f"inside the bone ({len(ins)})", f"outside ({len(outs)})"])
    ax.set_xlabel("Distance to the outer surface (mm)")
    ax.set_ylabel("Locations")
    ax.legend(fontsize=6)
    fs.panel(ax, "d", "Location to surface")
    gaps[["LocationID", "Vertebra", "surface_distance_mm", "inside_outer_surface"]].to_csv(DATA / "fig_ext_dataset_gaps.csv", index=False)
    ref[["LocationID", "Vertebra", "ProposedLigament", "X_mm", "Y_mm", "Z_mm"]].to_csv(DATA / "fig_ext_dataset_points.csv", index=False)
    fs.save(fig, FIG, "fig_ext_dataset")


# --------------------------------------------------------------------------- qualitative
def median_fold():
    s = pd.read_csv(S07 / "summary_by_fold.csv")
    s = s[(s.variant == "raw") & (s.subset == "all") & (s["mode"] == "class") & (s.method == "GCZ-RL")].sort_values("macro_mae_mm")
    return s.fold.iloc[1]


def fig_qualitative(level="L3"):
    fold = median_fold()
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    v, f = mesh(level)
    r = ref[ref.Vertebra == level]
    rp = r[["X_mm", "Y_mm", "Z_mm"]].to_numpy()
    cols = []
    for lig in REF_CLASSES + ["CL"]:
        g = r[r.ProposedLigament == lig]
        if len(g):
            cols.append({"kind": "spheres", "points": g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": fs.CLASS[lig], "size": 34})
    panels = {"Manual spring reference": cols}
    for m, kind in (("GCZ", "cubes"), ("GCZ-RL", "spheres")):
        g = pr[(pr.fold == fold) & (pr.method == m) & (pr.level == level)]
        lay = [{"kind": "spheres", "points": rp, "color": fs.EXPERT, "size": 20}]
        pts = g[["x", "y", "z"]].to_numpy()
        lay.append({"kind": kind, "points": pts, "color": fs.METHOD[m], "size": 18, "edge": 2.0})
        panels[m] = lay
        g.assign(fold=fold).to_csv(DATA / f"fig_ext_qualitative_{m.replace('-', '')}.csv", index=False)
    r.to_csv(DATA / "fig_ext_qualitative_reference.csv", index=False)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.9))
    for j, (name, lay) in enumerate(panels.items()):
        for i, vw in enumerate(("posterior", "left")):
            img = render_t(v, f, vw, lay, zoom=1.15, size=(1600, 1200), opacity=0.45)
            fs.show(axs[i, j], img)
            if i == 0:
                fs.panel(axs[i, j], "abc"[j], name)
            axs[i, j].text(0.02, 0.02, fs.VIEW_TITLE[vw], transform=axs[i, j].transAxes, fontsize=6, color=fs.MUTED)
    h = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4.5, label=l) for l in REF_CLASSES]
    h += [Line2D([], [], ls="", marker="o", color=fs.EXPERT, markersize=4.5, label="reference"),
          Line2D([], [], ls="", marker="s", color=fs.METHOD["GCZ"], markersize=4.5, label="GCZ"),
          Line2D([], [], ls="", marker="o", color=fs.METHOD["GCZ-RL"], markersize=4.5, label="GCZ-RL")]
    fig.legend(handles=h, loc="lower center", ncol=9, fontsize=6.3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.9)
    fig.text(0.5, 0.965, f"ANSYS L3, {FOLD_LABEL[fold]} (median GCZ-RL error of the three folds); reference classes provisional",
             ha="center", fontsize=6.5, color=fs.MUTED)
    fig.subplots_adjust(wspace=0.03, hspace=0.06, bottom=0.08, top=0.91)
    fs.save(fig, FIG, "fig_ext_qualitative")
    return fold


# -------------------------------------------------------------------------- quantitative
def fig_quantitative():
    pc = pd.read_csv(S07 / "per_class.csv")
    pl = pd.read_csv(S07 / "per_level.csv")
    pts = pd.read_csv(S07 / "reference_point_distances.csv")
    S = pd.read_csv(S07 / "summary_by_fold.csv")
    S = S[(S.variant == "raw") & (S.subset == "all") & (S["mode"] == "class")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axs[0, 0]
    x = np.arange(len(REF_CLASSES))
    for k, m in enumerate(["GCZ", "GCZ-RL"]):
        for fold in FOLD_MARK:
            g = pc[(pc.method == m) & (pc.fold == fold)].set_index("ligament").reindex(REF_CLASSES)
            ax.scatter(x + (k - 0.5) * 0.28 + (list(FOLD_MARK).index(fold) - 1) * 0.07, g.mae_mm, marker=FOLD_MARK[fold],
                       s=14, color=MCOL[m], edgecolors="white", linewidths=0.3, zorder=3)
    n = pc[(pc.method == "GCZ") & (pc.fold == "fold_held_S01")].set_index("ligament").reindex(REF_CLASSES)
    ax.set_xticks(x, [f"{l}\n(n={int(c)})" for l, c in zip(REF_CLASSES, n.n_ref)])
    ax.set_ylabel("Matched distance (mm)")
    ax.axhline(5, color=fs.NEUTRAL, ls=(0, (3, 2)), lw=0.6)
    fs.ygrid(ax)
    fs.panel(ax, "a", "By class")
    ax = axs[0, 1]
    x = np.arange(len(LEVELS))
    for k, m in enumerate(["GCZ", "GCZ-RL"]):
        for fold in FOLD_MARK:
            g = pl[(pl.method == m) & (pl.fold == fold)].set_index("level").reindex(LEVELS)
            ax.scatter(x + (k - 0.5) * 0.28 + (list(FOLD_MARK).index(fold) - 1) * 0.07, g.macro_mae_mm, marker=FOLD_MARK[fold],
                       s=14, color=MCOL[m], edgecolors="white", linewidths=0.3, zorder=3)
    nl = pl[(pl.method == "GCZ") & (pl.fold == "fold_held_S01")].set_index("level").reindex(LEVELS)
    ax.set_xticks(x, [f"{l}\n(n={int(c)})" for l, c in zip(LEVELS, nl.n_ref)])
    ax.set_ylabel("Macro matched distance (mm)")
    fs.ygrid(ax)
    fs.panel(ax, "b", "By vertebra")
    ax = axs[1, 0]
    cls = pts[(pts.variant == "raw") & (pts["mode"] == "class")]
    for m in ["GCZ", "GCZ + projection", "GCZ-RL"]:
        for fold in FOLD_MARK:
            d = np.sort(cls[(cls.method == m) & (cls.fold == fold)].nearest_pred_mm.to_numpy())
            ax.step(d, np.arange(1, len(d) + 1) / len(d) * 100, where="post", color=MCOL[m], lw=0.8,
                    ls={"fold_held_S01": "-", "fold_held_S02": "--", "fold_held_S03": ":"}[fold])
    for th in (2, 3, 5):
        ax.axvline(th, color=fs.NEUTRAL, lw=0.5, ls=(0, (2, 2)))
    ax.set_xlim(0, 25)
    ax.set_xlabel("Reference location to nearest same-class prediction (mm)")
    ax.set_ylabel("Reference locations (%)")
    fs.ygrid(ax)
    fs.panel(ax, "c", "Cumulative distribution (68 locations)")
    ax = axs[1, 1]
    labels = ["Pass@2", "Pass@3", "Pass@5", "Ref. ≤5 mm", "Pred. ≤5 mm"]
    keys = ["pass2_case_avg_pct", "pass3_case_avg_pct", "pass5_case_avg_pct", "ref_within_5mm_pct", "pred_within_5mm_pct"]
    x = np.arange(len(labels))
    for k, m in enumerate(["GCZ", "GCZ + projection", "GCZ-RL"]):
        g = S[S.method == m]
        mean = g[keys].mean().to_numpy()
        lo, hi = g[keys].min().to_numpy(), g[keys].max().to_numpy()
        ax.bar(x + (k - 1) * 0.26, mean, width=0.24, color=MCOL[m], label=m, edgecolor="white", lw=0.4)
        ax.errorbar(x + (k - 1) * 0.26, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=fs.INK, elinewidth=0.5, capsize=1.5)
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("%  (bar: mean of folds; line: range)")
    ax.legend(fontsize=6, ncol=1)
    fs.ygrid(ax)
    fs.panel(ax, "d", "Pass rates and coverage")
    h = [Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK]
    h += [Line2D([], [], ls="", marker="o", color=MCOL[m], markersize=4, label=m) for m in ("GCZ", "GCZ-RL")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pc.to_csv(DATA / "fig_ext_quantitative_per_class.csv", index=False)
    pl.to_csv(DATA / "fig_ext_quantitative_per_level.csv", index=False)
    cls.to_csv(DATA / "fig_ext_quantitative_cdf.csv", index=False)
    S[["fold", "method"] + keys].to_csv(DATA / "fig_ext_quantitative_rates.csv", index=False)
    fs.save(fig, FIG, "fig_ext_quantitative")


# ------------------------------------------------------------------------------ analysis
def fig_analysis():
    ax_ = pd.read_csv(S08 / "axis_decomposition_by_class.csv")
    conv = pd.read_csv(S08 / "convention_points.csv")
    pdiff = pd.read_csv(S07 / "paired_differences.csv")
    C = pd.read_csv(S07 / "summary_by_fold.csv")
    seeds = pd.read_csv(OUT / "a07_score" / "seed_robustness.csv") if (OUT / "a07_score" / "seed_robustness.csv").exists() else None
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    ax = axs[0, 0]
    g = ax_[ax_.method == "GCZ-RL"].set_index("ligament").reindex(REF_CLASSES)
    x = np.arange(len(REF_CLASSES))
    w = 0.25
    for k, (c, lab, col) in enumerate((("abs_dLR_mm", "left–right", "#9ecae1"), ("abs_dAP_mm", "anterior–posterior", "#4292c6"),
                                       ("abs_dSI_mm", "superior–inferior", "#08519c"))):
        ax.bar(x + (k - 1) * w, g[c], width=w * 0.95, color=col, label=lab)
    ax.plot(x, g.nearest_mm, ls="", marker="_", markersize=10, color=fs.INK, label="distance")
    ax.set_xticks(x, REF_CLASSES)
    ax.set_ylabel("Mean |component| (mm)")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "a", "Error components, GCZ-RL (post hoc)")
    ax = axs[0, 1]
    for k, lig in enumerate(REF_CLASSES):
        for j, (src, col) in enumerate((("training expert annotations", "#7f7f7f"), ("ANSYS spring endpoints", fs.CLASS[lig]))):
            z = conv[(conv.ligament == lig) & (conv.source == src)].z_n.to_numpy()
            jitter = np.random.default_rng(k * 10 + j).uniform(-0.1, 0.1, len(z))
            ax.scatter(k + (j - 0.5) * 0.36 + jitter, z, s=2.5 if j == 0 else 10, color=col, alpha=0.35 if j == 0 else 0.95,
                       linewidths=0, zorder=2 + j)
    ax.set_xticks(np.arange(len(REF_CLASSES)), REF_CLASSES)
    ax.set_ylabel("Normalized height z$_n$ (0 inferior, 1 superior)")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color="#7f7f7f", markersize=3, label="training expert annotations (14 vertebrae)"),
                       Line2D([], [], ls="", marker="o", color=fs.INK, markersize=4, label="ANSYS spring locations (class colour)")],
              fontsize=6, loc="lower right")
    fs.panel(ax, "b", "Annotation convention (post hoc)")
    ax = axs[1, 0]
    d = pdiff[(pdiff.variant == "raw") & (pdiff.subset == "all") & (pdiff["mode"] == "class")]
    for fold in FOLD_MARK:
        g = d[d.fold == fold]
        ax.scatter(g["mae_mm__GCZ"], g["delta_mae_mm_RL_minus_GCZ"], c=[fs.CLASS[l] for l in g.ligament], marker=FOLD_MARK[fold],
                   s=14, edgecolors="white", linewidths=0.3)
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xlabel("GCZ matched distance (mm)")
    ax.set_ylabel("GCZ-RL minus GCZ (mm)")
    fs.ygrid(ax)
    fs.panel(ax, "b" if False else "c", "Paired change per vertebra–class case")
    ax.legend(handles=[Line2D([], [], ls="", marker=FOLD_MARK[f], color="#555555", markersize=4, label=FOLD_LABEL[f]) for f in FOLD_MARK],
              fontsize=6, loc="upper right")
    ax = axs[1, 1]
    rows = []
    for var, lab in (("raw", "raw location"), ("surface", "closest surface point")):
        for mode, ml in (("class", "class"), ("agnostic", "class-agnostic")):
            for m in ("GCZ", "GCZ-RL"):
                g = C[(C.variant == var) & (C.subset == "all") & (C["mode"] == mode) & (C.method == m)]
                rows.append({"setting": f"{lab}, {ml}", "method": m, "mean": g.r2p_mean_mm.mean(), "min": g.r2p_mean_mm.min(), "max": g.r2p_mean_mm.max()})
    if seeds is not None:
        for m in ("GCZ", "GCZ-RL"):
            g = seeds[seeds.method == m]
            rows.append({"setting": f"seed offsets 0–{int(seeds.offset.max())}, class", "method": m, "mean": g.r2p_mean_mm.mean(),
                         "min": g.r2p_mean_mm.min(), "max": g.r2p_mean_mm.max()})
    R = pd.DataFrame(rows)
    settings = list(dict.fromkeys(R.setting))
    y = np.arange(len(settings))
    for k, m in enumerate(("GCZ", "GCZ-RL")):
        g = R[R.method == m].set_index("setting").reindex(settings)
        ax.errorbar(g["mean"], y + (k - 0.5) * 0.25, xerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt=fs.MARKER[m],
                    color=MCOL[m], ms=4, elinewidth=0.6, capsize=1.5, label=m)
    ax.set_yticks(y, settings, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("Reference to nearest prediction, mean (mm)")
    ax.legend(fontsize=6)
    fs.panel(ax, "d", "Sensitivity (marker: mean, line: range)")
    fig.tight_layout()
    g.to_csv(DATA / "fig_ext_analysis_axis.csv")
    R.to_csv(DATA / "fig_ext_analysis_sensitivity.csv", index=False)
    d.to_csv(DATA / "fig_ext_analysis_paired.csv", index=False)
    fs.save(fig, FIG, "fig_ext_analysis")


if __name__ == "__main__":
    fs.setup()
    which = sys.argv[1:] or ["dataset", "qualitative", "quantitative", "analysis"]
    for w in which:
        print(w, {"dataset": fig_dataset, "qualitative": fig_qualitative, "quantitative": fig_quantitative, "analysis": fig_analysis}[w]())
