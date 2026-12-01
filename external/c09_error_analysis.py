"""C09 - Per-landmark error analysis of GCZ-RL and per-vertebra comparison of GCZ, GCZ-RL, and SLD (Expert-Annotated Dataset)
and of GCZ and GCZ-RL (Experimental Dataset; SLD is not compared there).

Inputs are the saved predictions only; nothing is fitted or selected here.
  Expert-Annotated Dataset  part2_patient_loso_14/outputs/predictions_gcz.csv, predictions_gczrl.csv (published primary
                            run), the expert annotations (cases.landmarks), per_vertebra_per_ligament_metrics.csv
  Experimental Dataset      outputs/a06_predict/predictions.csv (frozen fold models), outputs/b01_revised/reference_revised.csv
                            (frozen candidates, checksum verified), outputs/c02_score/per_vertebra.csv

Per landmark: for every reference landmark, the Hungarian partner among the GCZ points and among the GCZ-RL points of its
vertebra and class is found; GCZ-RL point i derives from GCZ point i, so its correction vector is gczrl[i] - gcz[i].
Classes of the change of error: unchanged (|correction| < 0.01 mm), improved (error reduced by more than 0.25 mm),
harmful (increased by more than 0.25 mm), neutral (otherwise).
Writes outputs/c09_error_analysis/ (per-landmark tables, numbers.json) and outputs/figures_revised/fig_error_analysis,
fig_per_vertebra (PDF, SVG, PNG) with their value CSVs.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, sha256, write_json

import cases  # noqa: E402  (code/ligament, path set by common)

sys.path.insert(0, str(BASE / "paper"))
import figstyle as fs  # noqa: E402

P2 = BASE / "part2_patient_loso_14" / "outputs"   # primary outputs with the 3D Slicer + SlicerVMTK SLD
O = out_dir("c09_error_analysis")
FIG = out_dir("figures_revised")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
COLORS = {"GCZ": "#3d76c4", "GCZ-RL": "#e3241b", "SLD": "#2a6fbf"}
LABELS = {"GCZ": "Original GCZ", "GCZ-RL": "GCZ-RL (Extra Trees)", "SLD": "SLD"}


def pairs(P, G):
    d = np.linalg.norm(P[:, None] - G[None], axis=2)
    r, c = linear_sum_assignment(d)
    return dict(zip(c, r)), d


def classify(e0, e1, corr):
    if np.linalg.norm(corr) < 0.01:
        return "unchanged"
    if e1 < e0 - 0.25:
        return "improved"
    if e1 > e0 + 0.25:
        return "harmful"
    return "neutral"


def record(dataset, fold, vertebra, lig, rid, G, j, gz, rl, i0, i1, d0, d1, extra=None):
    corr = rl[i1] - gz[i1]
    dev = rl[i1] - G[j]
    return {"dataset": dataset, "fold": fold, "vertebra": vertebra, "ligament": lig, "reference_id": rid, **(extra or {}),
            "ref_x": G[j, 0], "ref_y": G[j, 1], "ref_z": G[j, 2], "gcz_x": gz[i0, 0], "gcz_y": gz[i0, 1], "gcz_z": gz[i0, 2],
            "corr_x": rl[i1, 0], "corr_y": rl[i1, 1], "corr_z": rl[i1, 2], "error_gcz_mm": d0[i0, j], "error_corrected_mm": d1[i1, j],
            "correction_x": corr[0], "correction_y": corr[1], "correction_z": corr[2], "correction_mm": float(np.linalg.norm(corr)),
            "change_mm": d1[i1, j] - d0[i0, j], "dominant_axis": ["LR", "AP", "SI"][int(np.argmax(np.abs(dev)))],
            "abs_LR": abs(dev[0]), "abs_AP": abs(dev[1]), "abs_SI": abs(dev[2]), "class": classify(d0[i0, j], d1[i1, j], corr)}


def expert_annotated():
    gz = pd.read_csv(P2 / "predictions_gcz.csv")
    rl = pd.read_csv(P2 / "predictions_gczrl.csv")
    rows = []
    key = ["patient", "level", "case", "ligament"]
    for (pat, lv, case, lig), g in rl.groupby(key):
        gt = (cases.landmarks(pat, lv) or {}).get(lig)
        if gt is None:
            continue
        G = np.atleast_2d(gt)
        g = g.sort_values("point_index")
        z = gz[(gz.patient == pat) & (gz.level == lv) & (gz.ligament == lig)].sort_values("point_index")
        assert list(z.point_index) == list(g.point_index), (case, lig)
        P0, P1 = z[["x", "y", "z"]].to_numpy(float), g[["x", "y", "z"]].to_numpy(float)
        m0, d0 = pairs(P0, G)
        m1, d1 = pairs(P1, G)
        sub = case.split("_")[0]                     # held-out subject of the leave-one-subject-out fold
        for j in sorted(set(m0) & set(m1)):
            rows.append(record("Expert-Annotated", f"fold_held_{sub}", case, lig, f"{case}-{lig}-{j}", G, j, P0, P1, m0[j], m1[j], d0, d1))
    return pd.DataFrame(rows)


def experimental():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == audit["reference_revised_sha256"], "frozen candidates changed"
    a06 = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    rows = []
    for fold in sorted(f for f in a06.fold.unique() if str(f).startswith("fold_")):
        for (lv, lig), gref in ref.groupby(["Vertebra", "ProposedLigament"]):
            G = gref[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
            sel = (a06.fold == fold) & (a06.level == lv) & (a06.ligament == lig)
            P0 = a06[sel & (a06.method == "GCZ")].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
            P1 = a06[sel & (a06.method == "GCZ-RL")].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
            if not len(P0) or not len(P1):
                continue
            m0, d0 = pairs(P0, G)
            m1, d1 = pairs(P1, G)
            for j, c in enumerate(gref.itertuples()):
                if j in m0 and j in m1:
                    extra = {"part": c.Part if isinstance(c.Part, str) else "", "side": c.Side if isinstance(c.Side, str) else ""}
                    rows.append(record("Experimental", fold, lv, lig, c.CandidateID, G, j, P0, P1, m0[j], m1[j], d0, d1, extra))
    return pd.DataFrame(rows)


def itl_lateral(d, key):
    """ITL lateral position relative to the vertebra (centre = mean x of its reference landmarks; x is left-right)."""
    cx = d.groupby(key).ref_x.transform("mean")
    it = d[d.ligament == "ITL"]
    c = cx[it.index]
    offset = ((it.gcz_x - c).abs() - (it.ref_x - c).abs()).mean()      # > 0: GCZ point lateral to the reference
    lat_corr = (np.sign(it.gcz_x - c) * it.correction_x).mean()       # > 0: correction moves outwards
    comp = np.abs(it[["correction_x", "correction_y", "correction_z"]].values).mean(0)
    return float(offset), float(lat_corr), comp


def per_vertebra_expert():
    P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
    P = P[~P.missing_prediction]
    pv = P.groupby(["method", "subject", "level"]).agg(macro_mae_mm=("mae_mm", "mean"), classes=("ligament", "nunique")).reset_index()
    pv["case"] = pv.subject + "_" + pv.level
    return pv


def numbers(A, B, pvA, pvB):
    cnt = lambda d, c, lig=None: int(((d["class"] == c) & ((d.ligament == lig) if lig else True)).sum())  # noqa: E731
    N = {"a_n": len(A), "a_unch": cnt(A, "unchanged"), "a_imp": cnt(A, "improved"), "a_harm": cnt(A, "harmful"), "a_neutral": cnt(A, "neutral"),
         "a_imp_itl": cnt(A, "improved", "ITL"), "a_n_itl": int((A.ligament == "ITL").sum()), "a_harm_isl": cnt(A, "harmful", "ISL"),
         "a_imp_isl": cnt(A, "improved", "ISL"), "a_maxcorr": round(float(A.correction_mm.max()), 1),
         "b_n": len(B), "b_unch": cnt(B, "unchanged"), "b_imp": cnt(B, "improved"), "b_harm": cnt(B, "harmful"),
         "b_harm_itl": cnt(B, "harmful", "ITL"), "b_imp_itl": cnt(B, "improved", "ITL"), "b_harm_isl": cnt(B, "harmful", "ISL"),
         "b_imp_isl": cnt(B, "improved", "ISL"), "b_maxcorr": round(float(B.correction_mm.max()), 1)}
    oa, la, _ = itl_lateral(A, ["vertebra"])
    ob, lb, cb = itl_lateral(B, ["fold", "vertebra"])
    assert oa < 0 < la and ob > 0, (oa, la, ob)
    # direction of the Experimental ITL corrections (recorded, not assumed; the text states what the data show): mean absolute component
    # per axis and the mean signed lateral component (> 0: outwards, toward the tip of the transverse process)
    N.update({"a_itl_medial": round(-oa, 1), "a_itl_latcorr": round(la, 1), "b_itl_lateral": round(ob, 1), "b_itl_latcorr": round(lb, 2),
              "b_itl_maxcorr": round(float(B[B.ligament == "ITL"].correction_mm.max()), 1),
              "b_itl_comp_LR_AP_SI": [round(float(x), 2) for x in cb], "b_itl_mainly_lateral": bool(cb[0] >= max(cb[1], cb[2]))})
    comp = B.groupby("ligament")[["abs_LR", "abs_AP", "abs_SI"]].mean()
    N["b_lr_classes"] = [l for l in CLASSES if comp.loc[l].idxmax() == "abs_LR"]
    # per vertebra, Expert-Annotated Dataset: GCZ-RL against GCZ and SLD (macro over the classes of each vertebra)
    w = pvA.pivot(index="case", columns="method", values="macro_mae_mm")
    N.update({"pv_n": int(len(w)), "pv_rl_below_gcz": int((w["GCZ-RL"] < w["GCZ"]).sum()), "pv_rl_below_sld": int((w["GCZ-RL"] < w["SLD"]).sum()),
              "pv_rl_min": round(float(w["GCZ-RL"].min()), 2), "pv_rl_max": round(float(w["GCZ-RL"].max()), 2),
              "pv_rl_worst": str(w["GCZ-RL"].idxmax())})
    # per vertebra, Experimental Dataset: fold means
    m = pvB.groupby(["method", "level"]).macro_mae_mm.mean().unstack(0)
    N.update({"pvB_rl_below_gcz": int((m["GCZ-RL"] < m["GCZ"]).sum()), "pvB_n": int(len(m)),
              "pvB_maxdiff": round(float((m["GCZ-RL"] - m["GCZ"]).abs().max()), 2)})
    return N


def fig_error_analysis(A, B):
    plt = fs.plt
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, d, lab, title in ((axs[0, 0], A, "a", "Expert-Annotated Dataset (held-out vertebrae)"), (axs[0, 1], B, "b", "Experimental Dataset (all folds)")):
        ax.scatter(d.correction_mm, d.change_mm, s=10, marker="o", c=[fs.CLASS[l] for l in d.ligament], alpha=0.85, edgecolors="black",
                   linewidths=0.2, zorder=3)
        ax.axhline(0, color=fs.INK, lw=0.6)
        ax.set_xlabel("Applied correction (mm)")
        ax.set_ylabel("Error change (mm; < 0: improved)")
        fs.ygrid(ax)
        fs.panel(ax, lab, title)
    from matplotlib.lines import Line2D
    axs[0, 0].legend(handles=[Line2D([], [], ls="", marker="o", color=fs.CLASS[l], mec="black", mew=0.2, label=l) for l in CLASSES], fontsize=5.6,
                     ncol=2, loc="upper right", title="class", title_fontsize=5.8)
    ax = axs[1, 0]
    x = np.arange(len(CLASSES))
    vals = []
    for k, (d, lab, col) in enumerate(((A, "Expert-Annotated", "#e3241b"), (B, "Experimental", "#f08a84"))):
        n = d.groupby("ligament").size().reindex(CLASSES)
        harm = d[d["class"] == "harmful"].groupby("ligament").size().reindex(CLASSES).fillna(0) / n * 100
        imp = d[d["class"] == "improved"].groupby("ligament").size().reindex(CLASSES).fillna(0) / n * 100
        xs = x + (k - 0.5) * 0.36
        ax.bar(xs, imp, width=0.33, color=col, label=f"{lab}: improved")
        ax.bar(xs, -harm, width=0.33, color=col, hatch="////", edgecolor="white", lw=0.2, label=f"{lab}: harmful")
        vals += [{"panel": "c", "dataset": lab, "ligament": l, "n": int(n[l]), "improved_pct": float(imp[l]), "harmful_pct": float(harm[l])} for l in CLASSES]
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("% of landmarks: improved (up) / harmful (down)")
    ax.set_ylim(-62, 108)
    ax.legend(fontsize=5.4, ncol=2, loc="upper left")
    fs.ygrid(ax)
    fs.panel(ax, "c", "Helpful and harmful corrections of GCZ-RL")
    ax = axs[1, 1]
    t = B.groupby("ligament")[["abs_LR", "abs_AP", "abs_SI"]].mean().reindex(CLASSES)
    for k, (c, lab, col) in enumerate((("abs_LR", "left-right", "#3d76c4"), ("abs_AP", "antero-posterior", "#999999"), ("abs_SI", "superior-inferior", "#333333"))):
        ax.bar(x + (k - 1) * 0.26, t[c], width=0.24, color=col, label=lab)
        vals += [{"panel": "d", "dataset": "Experimental", "ligament": l, "component": lab, "mean_abs_mm": float(t.loc[l, c])} for l in CLASSES]
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Mean absolute component (mm)")
    ax.legend(fontsize=6)
    fs.ygrid(ax)
    fs.panel(ax, "d", "Remaining deviation of GCZ-RL, Experimental")
    fig.tight_layout()
    pd.DataFrame(vals).to_csv(FIG / "data" / "fig_error_analysis_values.csv", index=False)
    return fs.save(fig, FIG, "fig_error_analysis")


def fig_per_vertebra(pvA, pvB):
    plt = fs.plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [14, 6]})
    cases_ = sorted(pvA.case.unique())
    x = np.arange(len(cases_))
    vals = []
    for i, m in enumerate(("GCZ", "GCZ-RL", "SLD")):
        g = pvA[pvA.method == m].set_index("case").reindex(cases_)
        if m == "SLD":       # light blue with a dark-blue edge and a dashed line, as SLD in the comparison figure
            axs[0].plot(x, g.macro_mae_mm, marker="^", ms=4.0, lw=0.9, ls=(0, (4, 2)), color="#8fbbe8", mfc="#b4d4f2", mec="#2a6fbf", mew=0.7,
                        label=LABELS[m])
        else:
            axs[0].plot(x, g.macro_mae_mm, marker="os"[i], ms=3.5, lw=0.8, color=COLORS[m], label=LABELS[m])
        vals += [{"dataset": "Expert-Annotated", "method": m, "vertebra": c, "macro_mae_mm": float(v)} for c, v in g.macro_mae_mm.items()]
    axs[0].set_xticks(x, [c.replace("_", " ") for c in cases_], rotation=60, fontsize=6)
    axs[0].set_ylabel("Macro MAE (mm)")
    fs.ygrid(axs[0])
    fs.panel(axs[0], "a", "Expert-Annotated Dataset (held-out vertebrae)")
    axs[0].legend(fontsize=5.8, ncol=3)
    for i, m in enumerate(("GCZ", "GCZ-RL")):
        g = pvB[pvB.method == m].groupby("level").macro_mae_mm.agg(["mean", "min", "max"]).reindex(LEVELS)
        xx = np.arange(5) + (i - 0.5) * 0.2
        axs[1].errorbar(xx, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt="os"[i], ms=3.5, color=COLORS[m], elinewidth=0.6, capsize=1.2)
        vals += [{"dataset": "Experimental", "method": m, "vertebra": lv, "macro_mae_mm": float(r["mean"]), "min": float(r["min"]), "max": float(r["max"])}
                 for lv, r in g.iterrows()]
    axs[1].set_xticks(np.arange(5), LEVELS)
    fs.ygrid(axs[1])
    fs.panel(axs[1], "b", "Experimental Dataset (GCZ, GCZ-RL)")
    axs[1].set_xlabel("Vertebra (marker: fold mean; line: range)", fontsize=6.0)
    fig.tight_layout()
    pd.DataFrame(vals).to_csv(FIG / "data" / "fig_per_vertebra_values.csv", index=False)
    return fs.save(fig, FIG, "fig_per_vertebra")


def main():
    fs.setup()
    (FIG / "data").mkdir(exist_ok=True)
    A, B = expert_annotated(), experimental()
    A.to_csv(O / "expert_annotated_gczrl_per_landmark.csv", index=False)
    B.to_csv(O / "experimental_gczrl_per_landmark.csv", index=False)
    pvA = per_vertebra_expert()
    pvA.to_csv(O / "per_vertebra_expert_annotated.csv", index=False)
    pvB = pd.read_csv(OUT / "c02_score" / "per_vertebra.csv")
    pvB = pvB[pvB.method.isin(["GCZ", "GCZ-RL"])]
    # cross-check: the macro MAE per method equals Table 5 (mean over classes of the class means)
    P = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
    t = P[~P.missing_prediction].groupby(["method", "ligament"]).mae_mm.mean().groupby("method").mean()
    o = pd.read_csv(P2 / "table_P2_2_overall.csv").set_index("method")
    N = numbers(A, B, pvA, pvB)
    N["table5_macro_mae_mm"] = {m: round(float(t[m]), 3) for m in t.index}
    assert all(abs(N["table5_macro_mae_mm"][m] - o.loc[m].filter(like="MAE").iloc[0]) < 1e-9 for m in t.index), (N["table5_macro_mae_mm"], o)
    N["inputs_sha256"] = {f: sha256(P2 / f) for f in ("predictions_gcz.csv", "predictions_gczrl.csv", "per_vertebra_per_ligament_metrics.csv")}
    N["inputs_sha256"]["a06_predictions.csv"] = sha256(OUT / "a06_predict" / "predictions.csv")
    N["inputs_sha256"]["reference_revised.csv"] = sha256(OUT / "b01_revised" / "reference_revised.csv")
    write_json(O / "numbers.json", N)
    files = list(fig_error_analysis(A, B)) + list(fig_per_vertebra(pvA, pvB))
    print(json.dumps({k: v for k, v in N.items() if k != "inputs_sha256"}, indent=1))
    print(", ".join(p.name for p in files))


if __name__ == "__main__":
    main()
