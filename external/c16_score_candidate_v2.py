"""C16 - Exploratory re-evaluation of GCZ, GCZ-RL, and SLD against candidate version 2 (c15) beside the frozen version 1.

The predictions are the stored, frozen ones (a06: GCZ, GCZ + projection, GCZ-RL of the three folds; c21: SLD, released implementation in 3D Slicer + SlicerVMTK); nothing is
retrained, tuned, or selected. Both reference versions are scored with the same code (c02 functions, code/ligament/metrics.py):
Hungarian matching within vertebra and class, MAE, Pass@d, coverage. Because the predictions are identical, every difference
between the two evaluations is caused by the moved reference points, not by the methods.
Writes outputs/c16_candidate_v2_scores/: summary_v1_v2.csv, per_class_v1_v2.csv, per_vertebra_v1_v2.csv, point_errors_v1_v2.csv
(all 69 candidates, every fold and method), changed_points_comparison.csv (the 29 moved candidates), coverage.csv, summary.json,
table rows (tab_ext_candidate_v2.tex, tab_s_candidate_v2_points.tex) and the figure fig_s_candidate_v2.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import linear_sum_assignment

from common import LEVELS, OUT, out_dir, sha256, write_json
import c02_score_all as c2  # noqa: E402  (load, gt_of, case_table, summary_rows: the scoring of the evaluation)
from b04_figures import FIG, fs, plt, Line2D  # noqa: E402

O = out_dir("c16_candidate_v2_scores")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
from common import sld_classes  # noqa: E402
SLD_CLASSES = sld_classes()          # classes with output of the SLD of the paper (released implementation, 3D Slicer + SlicerVMTK)
METHODS = ["GCZ", "GCZ + projection", "GCZ-RL", "SLD"]


def score(P, ref, tag):
    C, D = c2.case_table(P, c2.gt_of(ref), tag)
    S = c2.summary_rows(C, D, CLASSES)
    S["macro_mae_sld_classes_mm"] = S[[f"mae_{c}" for c in SLD_CLASSES]].mean(axis=1, skipna=False)
    S["pass5_sld_classes_pct"] = S[[f"pass5_{c}" for c in SLD_CLASSES]].mean(axis=1, skipna=False)
    return C, D, S


def point_errors(P, ref, tag):
    """Hungarian partner of every reference point among the predictions of its vertebra and class (per fold and method)."""
    rows = []
    for (fold, m), pred in P.items():
        for (lv, lig), g in ref.groupby(["Vertebra", "ProposedLigament"]):
            p = (pred.get(("EXP", lv)) or {}).get(lig)
            G = g[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
            if p is None or not len(p):
                for cid in g.CandidateID:
                    rows.append({"version": tag, "fold": fold, "method": m, "CandidateID": cid, "Vertebra": lv, "Ligament": lig, "matched": False})
                continue
            d = np.linalg.norm(p[:, None] - G[None], axis=2)
            r, c = linear_sum_assignment(d)
            part = dict(zip(c, r))
            for j, cid in enumerate(g.CandidateID):
                if j in part:
                    q = p[part[j]]
                    rows.append({"version": tag, "fold": fold, "method": m, "CandidateID": cid, "Vertebra": lv, "Ligament": lig, "matched": True,
                                 "ref_x": G[j, 0], "ref_y": G[j, 1], "ref_z": G[j, 2], "pred_x": q[0], "pred_y": q[1], "pred_z": q[2],
                                 "error_mm": float(d[part[j], j])})
    return pd.DataFrame(rows)


def main():
    fs.setup()
    v1 = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    v2 = pd.read_csv(OUT / "c15_candidate_v2" / "reference_candidate_v2.csv")
    s15 = json.loads((OUT / "c15_candidate_v2" / "summary.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == s15["v1_sha256"]
    assert sha256(OUT / "c15_candidate_v2" / "reference_candidate_v2.csv") == s15["v2_reference_sha256"]
    Q = pd.read_csv(OUT / "c15_candidate_v2" / "candidate_v2_qc.csv").set_index("CandidateID")
    P = c2.load(OUT / "a06_predict" / "predictions.csv")
    P.update(c2.load(OUT / "c21_sld_full" / "predictions_sld_slicer_released.csv"))
    C1, D1, S1 = score(P, v1, "v1")
    C2, D2, S2 = score(P, v2, "v2")
    # the v1 scoring must equal the reported scoring of the evaluation (c02)
    ref_c02 = pd.read_csv(OUT / "c02_score" / "summary.csv")
    ref_c02 = ref_c02[ref_c02.subset == "all"].set_index(["fold", "method"]).macro_mae_mm
    chk = S1.set_index(["fold", "method"]).macro_mae_mm
    v1_equals_c02 = bool(np.nanmax(np.abs(chk.values - ref_c02.reindex(chk.index).values)) < 1e-12)
    S = pd.concat([S1.assign(version="v1"), S2.assign(version="v2")])
    S.to_csv(O / "summary_v1_v2.csv", index=False)
    # per class (fold mean, min, max) and per vertebra
    pc = []
    for ver, s_ in (("v1", S1), ("v2", S2)):
        for m in METHODS:
            g = s_[s_.method == m]
            for lig in CLASSES + ["Mean", "Mean4"]:
                kM, kP = {"Mean": ("macro_mae_mm", "pass5_pct"), "Mean4": ("macro_mae_sld_classes_mm", "pass5_sld_classes_pct")}.get(lig, (f"mae_{lig}", f"pass5_{lig}"))
                pc.append({"version": ver, "method": m, "ligament": lig, "MAE_mm": g[kM].mean(), "MAE_min": g[kM].min(), "MAE_max": g[kM].max(),
                           "Pass5_percent": g[kP].mean(), "runs": len(g)})
    PC = pd.DataFrame(pc)
    PC.to_csv(O / "per_class_v1_v2.csv", index=False)
    pv = []
    for ver, C in (("v1", C1), ("v2", C2)):
        for (fold, m, lv), g in C.groupby(["fold", "method", "level"]):
            s = c2.summarize(g, [l for l in CLASSES if l in set(g.ligament)])
            pv.append({"version": ver, "fold": fold, "method": m, "level": lv, "macro_mae_mm": s["macro_mae_mm"], "pass5_pct": s["pass5"]})
    pd.DataFrame(pv).to_csv(O / "per_vertebra_v1_v2.csv", index=False)
    cov = pd.concat([C1, C2]).groupby(["subset", "method", "ligament"]).apply(lambda g: f"{int((~g.missing_prediction).sum())}/{len(g)}", include_groups=False)
    cov.rename("cases_with_output").reset_index().rename(columns={"subset": "version"}).to_csv(O / "coverage.csv", index=False)
    # point-level errors and the comparison of the 29 moved candidates
    E = pd.concat([point_errors(P, v1, "v1"), point_errors(P, v2, "v2")], ignore_index=True)
    E.to_csv(O / "point_errors_v1_v2.csv", index=False)
    e1 = E[E.version == "v1"].set_index(["fold", "method", "CandidateID"])
    e2 = E[E.version == "v2"].set_index(["fold", "method", "CandidateID"])
    rows = []
    for (fold, m, cid), r1 in e1.iterrows():
        if cid not in Q.index or not r1.matched:
            continue
        r2 = e2.loc[(fold, m, cid)]
        q = Q.loc[cid]
        same_partner = bool(np.allclose([r1.pred_x, r1.pred_y, r1.pred_z], [r2.pred_x, r2.pred_y, r2.pred_z]))
        rows.append({"CandidateID": cid, "Vertebra": q.Vertebra, "Ligament": q.Ligament, "fold": fold, "method": m,
                     "old_ref_XYZ": f"{q.v1_X_mm:.3f};{q.v1_Y_mm:.3f};{q.v1_Z_mm:.3f}", "new_ref_XYZ": f"{q.v2_X_mm:.3f};{q.v2_Y_mm:.3f};{q.v2_Z_mm:.3f}",
                     "reference_displacement_mm": q.reference_displacement_mm,
                     "matched_prediction_old_XYZ": f"{r1.pred_x:.3f};{r1.pred_y:.3f};{r1.pred_z:.3f}",
                     "matched_prediction_new_XYZ": f"{r2.pred_x:.3f};{r2.pred_y:.3f};{r2.pred_z:.3f}", "same_matched_prediction": same_partner,
                     "old_error_mm": r1.error_mm, "new_error_mm": r2.error_mm, "error_change_mm": r2.error_mm - r1.error_mm,
                     "cause": "reference displacement only (predictions identical in both evaluations)"})
    CP = pd.DataFrame(rows)
    CP.to_csv(O / "changed_points_comparison.csv", index=False)

    # ------------------------------------------------------------- summary
    def fm(s_, m, k):
        x = s_[s_.method == m][k]
        return [float(x.mean()), float(x.min()), float(x.max())]
    summ = {"v1_scoring_equals_reported_c02": v1_equals_c02, "predictions_sha256": {"a06": sha256(OUT / "a06_predict" / "predictions.csv"),
                                                                                    "c07_sld": sha256(OUT / "c21_sld_full" / "predictions_sld_slicer_released.csv")},
            "reference_sha256": {"v1": s15["v1_sha256"], "v2": s15["v2_reference_sha256"]}}
    for m in ("GCZ", "GCZ-RL", "SLD"):
        summ[m] = {ver: {"macro7_mm": fm(s_, m, "macro_mae_mm"), "pass5_7_pct": fm(s_, m, "pass5_pct"), "macro4_mm": fm(s_, m, "macro_mae_sld_classes_mm"),
                         "pass5_4_pct": fm(s_, m, "pass5_sld_classes_pct"), "CL_mm": fm(s_, m, "mae_CL"), "ITL_mm": fm(s_, m, "mae_ITL"),
                         "pass5_CL_pct": fm(s_, m, "pass5_CL"), "pass5_ITL_pct": fm(s_, m, "pass5_ITL")} for ver, s_ in (("v1", S1), ("v2", S2))}
    gr = lambda s_: (s_[s_.method == "GCZ-RL"].set_index("fold").macro_mae_mm - s_[s_.method == "GCZ"].set_index("fold").macro_mae_mm)  # noqa: E731
    summ["GCZRL_minus_GCZ_macro7_by_fold_mm"] = {"v1": gr(S1).round(4).to_dict(), "v2": gr(S2).round(4).to_dict()}
    sub = CP[CP.method.isin(["GCZ", "GCZ-RL", "SLD"])]
    summ["changed_points"] = {
        "pairs": len(sub), "error_change_mean_mm": sub.groupby("method").error_change_mm.mean().round(3).to_dict(),
        "share_lower_error_pct": sub.groupby("method").apply(lambda g: float((g.error_change_mm < 0).mean() * 100), include_groups=False).round(1).to_dict(),
        "same_matched_prediction_pct": float(sub.same_matched_prediction.mean() * 100),
        "spearman_displacement_vs_change_GCZRL": float(pd.Series(sub[sub.method == "GCZ-RL"].reference_displacement_mm).corr(sub[sub.method == "GCZ-RL"].error_change_mm, method="spearman"))}
    corr = sub[sub.method == "GCZ-RL"].groupby("CandidateID")[["old_error_mm", "new_error_mm"]].mean()
    summ["changed_points"]["GCZRL_mean_error_old_new_mm"] = [float(corr.old_error_mm.mean()), float(corr.new_error_mm.mean())]
    write_json(O / "summary.json", summ)

    # ------------------------------------------------------------- table rows
    def cell(v, d=2):
        return f"{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})" if v[2] - v[1] > 10 ** -d / 2 else f"{v[0]:.{d}f}"
    # table rows: GCZ and GCZ-RL only (final comparison structure; SLD is not compared on the Experimental Dataset, its scores stay
    # in summary.json and changed_points_comparison.csv)
    lines = []
    for lab, k, d in (("MAE, 7 classes (mm)", "macro7_mm", 2), ("Pass@5, 7 classes (\\%)", "pass5_7_pct", 1), ("MAE, CL (mm)", "CL_mm", 2),
                      ("MAE, ITL (mm)", "ITL_mm", 2)):
        cells = []
        for m in ("GCZ", "GCZ-RL"):
            for ver in ("v1", "v2"):
                v = summ[m][ver][k]
                assert not np.isnan(v[0]), (m, ver, k)
                cells.append(cell(v, d))
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (O / "tab_ext_candidate_v2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pt = []
    for cid, g in CP.groupby("CandidateID", sort=False):
        q = Q.loc[cid]
        val = {m: g[g.method == m][["old_error_mm", "new_error_mm"]].mean() for m in ("GCZ", "GCZ-RL")}
        conv = q.convention_QC.replace("not consistent with expert convention", "no").replace("consistent with expert convention", "yes")
        pt.append(f"{cid} & {q.Ligament} & {q.reference_displacement_mm:.2f} & {conv} & {val['GCZ'].old_error_mm:.2f} & {val['GCZ'].new_error_mm:.2f} & "
                  f"{val['GCZ-RL'].old_error_mm:.2f} & {val['GCZ-RL'].new_error_mm:.2f} \\\\")
    (O / "tab_s_candidate_v2_points.tex").write_text("\n".join(pt) + "\n", encoding="utf-8")
    figure(PC, CP, v1, v2, Q)
    print(json.dumps(summ, indent=1))


def figure(PC, CP, v1, v2, Q):
    surf = {lv: trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False) for lv in LEVELS}
    lv = "L3"
    v, f = np.asarray(surf[lv].vertices), np.asarray(surf[lv].faces)
    q = Q[Q.Vertebra == lv]
    imgs = []
    for lig, view, zoom in (("CL", "posterior", 1.25), ("ITL", "superior", 1.1)):
        g = q[q.Ligament == lig]
        a, b = g[["v1_X_mm", "v1_Y_mm", "v1_Z_mm"]].to_numpy(), g[["v2_X_mm", "v2_Y_mm", "v2_Z_mm"]].to_numpy()
        lay = [{"kind": "lines", "pairs": list(zip(a, b)), "color": "#555555", "radius": 0.3},
               {"kind": "spheres", "points": a, "color": "#c62828", "size": 34}, {"kind": "cubes", "points": b, "color": "#1b7a3a", "edge": 3.0}]
        imgs.append((f"({'ab'[lig == 'ITL']}) {lig}, L3: version 1 (red) and version 2 (green)", fs.render(v, f, view, lay, zoom=zoom, size=(1100, 900))))
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.35, wspace=0.25)
    for k, (t, im) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, k])
        fs.show(ax, im)
        ax.set_title(t, fontsize=6.5)
    ax = fig.add_subplot(gs[1, 0])
    cats = ["CL", "ITL", "Mean"]
    cols = {"GCZ": fs.METHOD["GCZ"], "GCZ-RL": fs.METHOD["GCZ-RL"]}          # Experimental Dataset: GCZ and GCZ-RL only
    x = np.arange(len(cats))
    k = 0
    for m in cols:
        for ver, alpha, hatch in (("v1", 1.0, ""), ("v2", 0.55, "////")):
            g = PC[(PC.version == ver) & (PC.method == m)].set_index("ligament").reindex(cats)
            xs = x + (k - 1.5) * 0.17
            h = g.MAE_mm.to_numpy(float)
            assert not np.isnan(h).any(), (m, ver)
            ax.bar(xs, h, width=0.16, color=cols[m], alpha=alpha, hatch=hatch, edgecolor="white", lw=0.2)
            for xi, hi in zip(xs, h):
                ax.text(xi, hi + 0.2, f"{hi:.1f}", ha="center", va="bottom", fontsize=4.6, rotation=90)
            k += 1
    ax.set_xticks(x, ["CL", "ITL", "Mean (7 classes)"])
    ax.set_ylabel("MAE (mm)")
    ax.set_ylim(0, max(16, float(np.nanmax(PC[PC.ligament.isin(cats) & PC.method.isin(list(cols))].MAE_mm)) * 1.25))
    fs.ygrid(ax)
    fs.panel(ax, "c", "MAE against version 1 (solid) and version 2 (hatched)")
    hh = [Line2D([], [], ls="", marker="s", color=cols[m], label=m) for m in cols]
    ax.legend(handles=hh, fontsize=5.5, loc="upper right", ncol=2)
    ax = fig.add_subplot(gs[1, 1])
    for m, mk in (("GCZ", "s"), ("GCZ-RL", "o")):
        g = CP[CP.method == m]
        ax.scatter(g.reference_displacement_mm, g.error_change_mm, s=9, marker=mk, color=cols[m], alpha=0.75, label=m, edgecolors="none")
    ax.axhline(0, color=fs.INK, lw=0.6)
    lim = float(np.nanmax(CP.reference_displacement_mm)) * 1.05
    ax.plot([0, lim], [0, -lim], color="#9e9e9e", lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("Reference displacement, version 1 to 2 (mm)")
    ax.set_ylabel("Change of the matched error (mm)")
    ax.legend(fontsize=5.5, loc="lower left")
    fs.ygrid(ax)
    fs.panel(ax, "d", "29 moved candidates, every fold (dashed: change = $-$displacement)")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.09)
    fs.save(fig, FIG, "fig_s_candidate_v2")
    plt.close(fig)
    PC[PC.method.isin(list(cols))].to_csv(FIG / "data" / "fig_s_candidate_v2_values.csv", index=False)


if __name__ == "__main__":
    main()
