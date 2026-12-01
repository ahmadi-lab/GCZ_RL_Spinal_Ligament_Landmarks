"""C12 - Point-level error analysis of GCZ and GCZ-RL on the Experimental Dataset, with the anatomical QC status of every
candidate (c11) and the analyses of why the residual correction does not transfer.

Inputs (all saved; nothing is fitted, tuned, or selected): per-landmark pairs of c09 (Hungarian partners of every candidate
among the GCZ and the GCZ-RL points of its vertebra and class, all three folds), anatomical QC of c11, atlas diagnostics of
a06, expert proximity of b03, and the feature-distribution comparison of the extension round (feature_stability.csv).
The candidates, the metrics (MAE, Pass@5), and the predictions are those of the evaluation; no candidate is removed.
Writes outputs/c12_error_analysis/{experimental_point_errors.csv, per_ligament.csv, per_vertebra.csv, by_qc_status.csv,
associations.json} and outputs/figures_revised/fig_s_failure_cases.*
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.stats import spearmanr

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, write_json
from b04_figures import FIG, fs, plt, Line2D  # noqa: E402

O = out_dir("c12_error_analysis")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
FEAT = EXTENSIONS_OUT / "diagnosis" / "feature_stability.csv"


def main():
    fs.setup()
    D = pd.read_csv(OUT / "c09_error_analysis" / "experimental_gczrl_per_landmark.csv")
    Q = pd.read_csv(OUT / "c11_anatomical_qc" / "anatomical_qc_table.csv").set_index("CandidateID")
    A = pd.read_csv(OUT / "a06_predict" / "atlas_diagnostics.csv")
    surf = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices, float) for lv in LEVELS}
    mid = {lv: v[:, 0].mean() for lv, v in surf.items()}
    rows = []
    for r in D.itertuples():
        q = Q.loc[r.reference_id]
        c = np.array([r.correction_x, r.correction_y, r.correction_z])
        n = np.linalg.norm(c)
        out_sign = np.sign(r.gcz_x - mid[r.vertebra])
        rows.append({"Fold": r.fold, "CandidateID": r.reference_id, "Vertebra": r.vertebra, "Ligament": r.ligament,
                     "Reference_XYZ": f"{r.ref_x:.3f};{r.ref_y:.3f};{r.ref_z:.3f}", "GCZ_XYZ": f"{r.gcz_x:.3f};{r.gcz_y:.3f};{r.gcz_z:.3f}",
                     "GCZ_RL_XYZ": f"{r.corr_x:.3f};{r.corr_y:.3f};{r.corr_z:.3f}", "GCZ_Error_mm": r.error_gcz_mm, "GCZ_RL_Error_mm": r.error_corrected_mm,
                     "Error_Difference_mm": r.error_corrected_mm - r.error_gcz_mm, "Abs_Error_Difference_mm": abs(r.error_corrected_mm - r.error_gcz_mm),
                     "Correction_Magnitude_mm": n, "Correction_Direction_LR_AP_SI": (f"{c[0] / n:.2f};{c[1] / n:.2f};{c[2] / n:.2f}" if n > 0 else "0;0;0"),
                     "Correction_Lateral_Outward_mm": float(out_sign * c[0]), "Effect": "",
                     "Remaining_Deviation_Dominant_Axis": r.dominant_axis, "Anatomical_QC_Status": q.QC_status,
                     "Robust_Mahalanobis": q.robust_mahalanobis, "In_Calibrated_Region": q.in_calibrated_region,
                     "Distance_To_Nearest_Registered_Expert_mm": q.closest_registered_expert_mm})
    E = pd.DataFrame(rows)
    E["Effect"] = D["class"].values                                   # improved / harmful / neutral / unchanged (threshold 0.25 mm)
    E.to_csv(O / "experimental_point_errors.csv", index=False)
    agg = dict(n=("GCZ_Error_mm", "size"), GCZ_Error_mm=("GCZ_Error_mm", "mean"), GCZ_RL_Error_mm=("GCZ_RL_Error_mm", "mean"),
               Error_Difference_mm=("Error_Difference_mm", "mean"), Correction_Magnitude_mm=("Correction_Magnitude_mm", "mean"),
               improved=("Effect", lambda s: int((s == "improved").sum())), harmful=("Effect", lambda s: int((s == "harmful").sum())),
               unchanged=("Effect", lambda s: int((s == "unchanged").sum())))
    PL = E.groupby("Ligament").agg(**agg).reindex(CLASSES)
    PV = E.groupby("Vertebra").agg(**agg)
    PQ = E.groupby("Anatomical_QC_Status").agg(**agg)
    PL.to_csv(O / "per_ligament.csv")
    PV.to_csv(O / "per_vertebra.csv")
    PQ.to_csv(O / "by_qc_status.csv")
    # associations (descriptive; candidate-fold pairs share candidates and vertebrae, so no p value is interpreted)
    per_cand = E.groupby("CandidateID").agg(GCZ=("GCZ_Error_mm", "mean"), RL=("GCZ_RL_Error_mm", "mean"), diff=("Error_Difference_mm", "mean"),
                                            prox=("Distance_To_Nearest_Registered_Expert_mm", "first"), md=("Robust_Mahalanobis", "first"),
                                            qc=("Anatomical_QC_Status", "first"), lig=("Ligament", "first"))
    rho = lambda a, b: float(spearmanr(a, b, nan_policy="omit").statistic)  # noqa: E731
    vf = E.groupby(["Fold", "Vertebra"]).GCZ_Error_mm.mean().reset_index().merge(A.rename(columns={"fold": "Fold", "level": "Vertebra"}), on=["Fold", "Vertebra"])
    feat = pd.read_csv(FEAT) if FEAT.exists() else pd.DataFrame()
    harm = E[E.Effect == "harmful"]
    assoc = {
        "pairs": len(E), "candidates": int(E.CandidateID.nunique()),
        "macro_mae_check_mm": {"GCZ": float(E.groupby(["Fold", "Ligament", "Vertebra"]).GCZ_Error_mm.mean().groupby(["Fold", "Ligament"]).mean().groupby("Fold").mean().mean()),
                               "GCZ-RL": float(E.groupby(["Fold", "Ligament", "Vertebra"]).GCZ_RL_Error_mm.mean().groupby(["Fold", "Ligament"]).mean().groupby("Fold").mean().mean())},
        "by_qc_status_mean_error_mm": {s: {"GCZ": float(g.GCZ_Error_mm.mean()), "GCZ-RL": float(g.GCZ_RL_Error_mm.mean()), "difference": float(g.Error_Difference_mm.mean()),
                                           "pairs": len(g)} for s, g in E.groupby("Anatomical_QC_Status")},
        "spearman_candidate_GCZRL_error_vs_expert_proximity": rho(per_cand.RL, per_cand.prox),
        "spearman_candidate_GCZRL_error_vs_mahalanobis": rho(per_cand.RL, per_cand.md),
        "spearman_vertebra_GCZ_error_vs_full_icp_residual": rho(vf.GCZ_Error_mm, vf.full_icp_residual_mm),
        "vertebra_fold_units": len(vf),
        "correction_magnitude_mm": {"median": float(E.Correction_Magnitude_mm.median()), "max": float(E.Correction_Magnitude_mm.max()),
                                    "harmful_median": float(harm.Correction_Magnitude_mm.median()) if len(harm) else None},
        "harmful_corrections_lateral_outward_share": float((harm.Correction_Lateral_Outward_mm > 0).mean()) if len(harm) else None,
        "features_median_SMD_expert_vs_experimental_above_0.8": (feat[feat.median_SMD_expert_vs_experimental_within_class > 0.8].feature.tolist() if len(feat) else []),
        "features_median_SMD_expert_vs_experimental_max": (float(feat.median_SMD_expert_vs_experimental_within_class.max()) if len(feat) else None),
        "features_median_SMD_between_training_subjects_max": (float(feat.median_SMD_between_subjects_within_class.max()) if len(feat) else None),
        "interpretation_rule": "descriptive: three folds share one specimen and the candidates of a vertebra are dependent; no test is interpreted"}
    write_json(O / "associations.json", assoc)
    failure_figure(E, surf)
    print(json.dumps(assoc, indent=1))
    print(PL.round(2).to_string()); print(PV.round(2).to_string()); print(PQ.round(2).to_string())


def failure_figure(E, surf):
    """Largest GCZ-RL errors and the largest harmful correction, plus a well-localized case, in the median fold."""
    s = pd.read_csv(OUT / "c02_score" / "summary.csv")
    s = s[(s.subset == "all") & (s.method == "GCZ-RL")].sort_values("macro_mae_mm")
    fold = s.fold.iloc[1]
    F = E[E.Fold == fold]
    picks = []
    for lig in ("CL", "ITL", "ALL"):
        picks.append(("largest error", F[F.Ligament == lig].sort_values("GCZ_RL_Error_mm").iloc[-1]))
    harm = F[F.Effect == "harmful"].sort_values("Error_Difference_mm")
    if len(harm):
        picks.append(("most harmful correction", harm.iloc[-1]))
    picks.append(("well localized", F.sort_values("GCZ_RL_Error_mm").iloc[0]))
    faces = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).faces) for lv in LEVELS}
    xyz = lambda t: np.array([float(x) for x in t.split(";")])  # noqa: E731
    imgs = []
    for why, r in picks:
        lv = r.Vertebra
        ref, g, c = xyz(r.Reference_XYZ), xyz(r.GCZ_XYZ), xyz(r.GCZ_RL_XYZ)
        lay = [{"kind": "lines", "pairs": [(c, ref)], "color": "#7a7a7a", "radius": 0.35}, {"kind": "lines", "pairs": [(g, c)], "color": "#111111", "radius": 0.45},
               {"kind": "spheres", "points": ref[None], "color": fs.EXPERT, "size": 46}, {"kind": "cubes", "points": g[None], "color": fs.METHOD["GCZ"], "edge": 3.4},
               {"kind": "spheres", "points": c[None], "color": fs.METHOD["GCZ-RL"], "size": 40}]
        view = {"ITL": "superior", "ALL": "superior", "ISL": "left", "SSL": "left", "LF": "posterior", "PLL": "posterior", "CL": "left"}.get(r.Ligament, "posterior")
        qc = r.Anatomical_QC_Status.replace(" with expert convention", "")
        imgs.append((f"{why}\n{r.CandidateID}, {r.Ligament} ({qc})\nGCZ {r.GCZ_Error_mm:.1f} mm, GCZ-RL {r.GCZ_RL_Error_mm:.1f} mm",
                     fs.render(surf[lv], faces[lv], view, lay, zoom=1.15, size=(1000, 900))))
    fig, axs = plt.subplots(1, len(imgs), figsize=(7.2, 2.5))
    for ax, (t, im) in zip(np.atleast_1d(axs), imgs):
        fs.show(ax, im)
        ax.set_title(t, fontsize=5.4, linespacing=1.15)
    h = [Line2D([], [], ls="", marker="o", color=fs.EXPERT, markersize=4.5, label="candidate"),
         Line2D([], [], ls="", marker="s", color=fs.METHOD["GCZ"], markersize=4.5, label="GCZ"),
         Line2D([], [], ls="", marker="o", color=fs.METHOD["GCZ-RL"], markersize=4.5, label="GCZ-RL"),
         Line2D([], [], color="#222222", lw=1.0, label="applied correction"), Line2D([], [], color="#9e9e9e", lw=0.8, label="remaining deviation")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=5.8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.76, bottom=0.12, wspace=0.05)
    fs.save(fig, FIG, "fig_s_failure_cases")
    plt.close(fig)
    pd.DataFrame([dict(reason=w, **r.to_dict()) for w, r in picks]).to_csv(O / "failure_cases.csv", index=False)


if __name__ == "__main__":
    main()
