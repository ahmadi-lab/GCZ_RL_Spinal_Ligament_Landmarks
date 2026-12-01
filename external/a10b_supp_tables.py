"""A10b - Supplementary tables of the additional anatomical evaluation (written from the outputs)."""
from __future__ import annotations

import json

import pandas as pd

from common import FINAL, OUT
from a10_tables import mr, num, write

S07 = OUT / "a07_score"


def locations_table():
    ref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    lines = []
    for r in ref.itertuples():
        stiff = r.stiffness_values_N_per_m.replace(";", ", ")
        lines.append(f"{r.LocationID} & {r.X_mm:.1f} & {r.Y_mm:.1f} & {r.Z_mm:.1f} & {r.x_n:.2f} & {r.y_n:.2f} & {r.z_n:.2f} & "
                     f"{r.u_lateral:.2f} & {r.ProposedLigament} & {r.rule_margin:.2f} & {r.n_springs} & {stiff} & "
                     f"{r.surface_distance_mm:.2f}{'' if r.inside_outer_surface else '$^{o}$'} \\\\")
    write("tab_s_locations.tex", lines)


def folds_table():
    S = pd.read_csv(S07 / "summary_by_fold.csv")
    S = S[(S.variant == "raw") & (S.subset == "all")]
    lines = []
    for mode, ml in (("class", "class-specific"), ("agnostic", "class-agnostic")):
        for fold in ("fold_held_S01", "fold_held_S02", "fold_held_S03"):
            for m in ("GCZ", "GCZ + projection", "GCZ-RL"):
                g = S[(S["mode"] == mode) & (S.fold == fold) & (S.method == m)].iloc[0]
                lines.append(f"{ml} & {fold.replace('fold_held_', 'held-out ')} & {m} & {num(g.macro_mae_mm, 2)} & "
                             f"{num(g.pass2_case_avg_pct, 1)} & {num(g.pass3_case_avg_pct, 1)} & {num(g.pass5_case_avg_pct, 1)} & "
                             f"{num(g.r2p_mean_mm, 2)} & {num(g.p2r_mean_mm, 2)} & {num(g.ref_within_5mm_pct, 1)} \\\\")
        if mode == "class":
            lines.append("\\midrule")
    write("tab_s_folds.tex", lines)


def seeds_table():
    p = S07 / "seed_robustness.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    lines = []
    for k, g in d.groupby("offset"):
        row = [str(int(k))]
        for m in ("GCZ", "GCZ-RL"):
            h = g[g.method == m]
            row += [mr(h.macro_mae_mm), mr(h.r2p_mean_mm)]
        lines.append(" & ".join(row) + " \\\\")
    write("tab_s_seeds.tex", lines)


def independence_table():
    df = pd.read_csv(OUT / "a04_independence" / "shape_distances.csv")
    lines = []
    for lv, g in df.groupby("ansys_level"):
        b = g.loc[g.symmetric_mean_distance_mm.idxmin()]
        same = g[g.same_level]
        lines.append(f"{lv} & {b.training_vertebra.replace('_', ' ')} & {b.symmetric_mean_distance_mm:.2f} & {b.hausdorff_mm:.1f} & "
                     f"{b.rms_radius_ratio:.3f} & {same.symmetric_mean_distance_mm.min():.2f}--{same.symmetric_mean_distance_mm.max():.2f} \\\\")
    tr = pd.read_csv(OUT / "a04_independence" / "shape_distances_training.csv")
    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{Between the training subjects at the same level: "
                 f"{tr.symmetric_mean_distance_mm.min():.2f}--{tr.symmetric_mean_distance_mm.max():.2f}~mm}} \\\\")
    write("tab_s_independence.tex", lines)


if __name__ == "__main__":
    locations_table()
    folds_table()
    seeds_table()
    independence_table()
