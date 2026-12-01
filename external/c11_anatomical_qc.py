"""C11 - Anatomical quality control of the 69 frozen candidate landmarks of the Experimental Dataset.

Independent of every prediction (no GCZ, GCZ-RL, or SLD output is read). Each candidate is compared, with its exact stored
coordinates, with the expert annotations of the 14 lumbar vertebrae of the Expert-Annotated Dataset:
  geometry    vertex of its own reconstructed outer surface; side label against the midline (c10)
  position    normalized position (u = |x_n - 0.5|, y_n, z_n) inside the 2.5-97.5 percentile range of the expert points of the
              same class and part (c03); robust Mahalanobis distance to that expert distribution (minimum covariance
              determinant); membership in the calibrated GCZ region of its class, built from the 14 expert-annotated vertebrae
  CL          distance to the vertebra with which the facet joint is formed, against the expert CL points (c03)
  ITL         distance to the lateral tip of its transverse process, against the expert ITL points measured identically on
              the 14 expert-annotated vertebrae
QC status: consistent / questionable (deviates from the expert distribution in position or region) / inconsistent with the
expert convention (CL away from the facet joint margin; ITL away from the transverse-process tip). Nothing is moved or
relabeled in the evaluation reference. A separate proposal file (CL: c08 rule; ITL: tip rule) is written for clinician
review and is never used for scoring. Figures: anatomical review of all five vertebrae; CL and ITL close-ups.
Outputs: outputs/c11_anatomical_qc/, outputs/figures_revised/fig_s_anatomical_review.*, fig_s_cl_itl_closeups.*
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from scipy.stats import chi2
from sklearn.covariance import MinCovDet

from common import LEVELS, OUT, out_dir, sha256, write_json

import cases  # noqa: E402  (code/ligament)
import gcz  # noqa: E402
from b04_figures import FIG, fs, plt, Line2D  # noqa: E402

O = out_dir("c11_anatomical_qc")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
TRAIN = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
QC_COL = {"consistent": "#37474f", "questionable": "#fdd835", "inconsistent with expert convention": "#c62828"}
QC_KIND = {"consistent": ("spheres", "o"), "questionable": ("cubes", "s"), "inconsistent with expert convention": ("spheres", "o")}
MAHA_THR = float(np.sqrt(chi2.ppf(0.975, 3)))


def surf(lv):
    m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def tip_distance(verts, p):
    """Distance of p to the most lateral vertex on its side of the mid-sagittal plane (x-centroid of the mesh)."""
    mid = verts[:, 0].mean()
    side = np.sign(p[0] - mid)
    tip = verts[np.argmax(side * (verts[:, 0] - mid))]
    return float(np.linalg.norm(p - tip)), tip


def expert_itl_tips():
    out = []
    for pat, lvls in TRAIN.items():
        for lv in lvls:
            v = cases.mesh(pat, lv, "vtk")
            g = (cases.landmarks(pat, lv) or {}).get("ITL")
            if v is None or g is None:
                continue
            for p in np.atleast_2d(g):
                out.append(tip_distance(v, p)[0])
    return np.array(out)


def thresholds_all_lumbar():
    data = cases.train_dict([(p, l) for p, ls in TRAIN.items() for l in ls], "vtk")
    return gcz.build_thresholds(data)


def main():
    fs.setup()
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == audit["reference_revised_sha256"], "frozen reference changed"
    aud = pd.read_csv(OUT / "c03_label_audit" / "candidate_audit.csv").set_index("CandidateID")
    ex = pd.read_csv(OUT / "c03_label_audit" / "expert_points_training.csv")
    c10 = pd.read_csv(OUT / "c10_reference_verification" / "candidate_checks.csv").set_index("CandidateID")
    ind = pd.read_csv(OUT / "figures_revised" / "data" / "fig_experimental_independence_points.csv").drop_duplicates("CandidateID").set_index("CandidateID")
    prop_cl = pd.read_csv(OUT / "c08_cl_proposal" / "cl_proposals_for_review.csv").set_index("CandidateID")
    cl_ex = ex[(ex.ligament == "CL") & ex.part.isin(["S", "I"])]
    cl_p95 = float(np.nanquantile(np.where(cl_ex.part == "S", cl_ex.d_cranial_neighbor_mm, cl_ex.d_caudal_neighbor_mm), 0.95))
    itl_tips = expert_itl_tips()
    itl_p95, itl_med = float(np.quantile(itl_tips, 0.95)), float(np.median(itl_tips))
    thr = thresholds_all_lumbar()
    S = {lv: surf(lv) for lv in LEVELS}
    region = {(lv, lig): cKDTree(gcz.candidate_vertices(S[lv][0], lig, thr)) for lv in LEVELS for lig in CLASSES}   # region vertex coordinates
    trees = {lv: cKDTree(S[lv][0]) for lv in LEVELS}
    # robust expert distributions of the normalized position, per class (and part where the class has parts)
    maha = {}
    for lig in CLASSES:
        e = ex[ex.ligament == lig]
        groups = {"*": e} if lig in ("SSL", "ITL") else {p: g for p, g in e.groupby(e.part.fillna("*"))}
        for p, g in groups.items():
            X = g[["u", "y_n", "z_n"]].to_numpy(float)
            if len(X) >= 10:
                mcd = MinCovDet(random_state=0).fit(X)
                maha[(lig, p)] = (mcd, float(np.quantile(np.sqrt(mcd.mahalanobis(X)), 0.95)))
    rows, proposals = [], []
    for c in ref.itertuples():
        lv, lig = c.Vertebra, c.ProposedLigament
        p = np.array([c.X_mm, c.Y_mm, c.Z_mm])
        part = c.Part if isinstance(c.Part, str) else ""
        a, k10 = aud.loc[c.CandidateID], c10.loc[c.CandidateID]
        key = (lig, "*") if lig in ("SSL", "ITL") else (lig, part if (lig, part) in maha else "*")
        md = float(np.sqrt(maha[key][0].mahalanobis(np.array([[a.u, a.y_n, a.z_n]]))[0])) if key in maha else np.nan
        in_region = bool(region[(lv, lig)].query(p)[0] < 1e-9)          # the candidate is a surface vertex (c10)
        tipd, tip = tip_distance(S[lv][0], p) if lig == "ITL" else (np.nan, None)
        reasons, hard = [], []
        if not bool(a.all_in_expert_range):
            reasons.append("normalized position outside the 2.5-97.5 percentile range of the expert points")
        if np.isfinite(md) and md > MAHA_THR:
            reasons.append(f"robust Mahalanobis distance {md:.1f} > {MAHA_THR:.2f}")
        if not in_region:
            reasons.append("outside the calibrated region of its class")
        if c.position_rule_class != lig:
            reasons.append(f"position rule suggests {c.position_rule_class}")
        if lig == "CL":
            if np.isfinite(a.d_articulating_neighbor_mm) and a.d_articulating_neighbor_mm > cl_p95:
                hard.append(f"{a.d_articulating_neighbor_mm:.1f} mm from the articulating vertebra (expert 95th percentile {cl_p95:.1f} mm)")
            elif not np.isfinite(a.d_articulating_neighbor_mm):
                reasons.append("articulating vertebra (T12) not in the model: facet distance not assessable")
        if lig == "ITL" and tipd > itl_p95:
            hard.append(f"{tipd:.1f} mm from the transverse-process tip (expert 95th percentile {itl_p95:.1f} mm)")
        status = "inconsistent with expert convention" if hard else ("questionable" if reasons else "consistent")
        q = ""
        if lig == "CL":
            q = (f"Does {c.CandidateID} lie on the capsular attachment at the facet joint margin of the {'superior' if part == 'S' else 'inferior'} "
                 f"articular process ({'left' if c.Side == 'L' else 'right'})? If not, mark the attachment.")
        elif lig == "ITL":
            q = (f"Should the intertransverse attachment of {c.CandidateID} be at the tip of the transverse process (convention of the "
                 f"Expert-Annotated Dataset) or at the marked position medial to it?")
        elif status != "consistent":
            q = f"Is {c.CandidateID} on the attachment of {lig}" + (f" ({'superior' if part == 'S' else 'inferior'} part)" if part in ("S", "I") else "") + "?"
        rows.append({"CandidateID": c.CandidateID, "Vertebra": lv, "Ligament_provisional": lig, "Part": part, "Side": c.Side if isinstance(c.Side, str) else "",
                     "X_mm": c.X_mm, "Y_mm": c.Y_mm, "Z_mm": c.Z_mm, "surface_vertex": bool(k10.is_surface_vertex), "own_vertebra": bool(k10.own_vertebra_nearest),
                     "side_consistent": bool(k10.side_consistent), "u": a.u, "y_n": a.y_n, "z_n": a.z_n, "in_expert_range": bool(a.all_in_expert_range),
                     "robust_mahalanobis": md, "mahalanobis_outlier": bool(np.isfinite(md) and md > MAHA_THR), "in_calibrated_region": in_region,
                     "position_rule_class": c.position_rule_class, "closest_registered_expert_mm": float(ind.loc[c.CandidateID, "closest_registered_expert_mm"]),
                     "CL_distance_to_articulating_mm": a.d_articulating_neighbor_mm if lig == "CL" else np.nan,
                     "ITL_tip_distance_mm": tipd, "QC_status": status, "QC_reasons": "; ".join(hard + reasons), "clinician_question": q})
        if lig == "CL" and c.CandidateID in prop_cl.index and np.isfinite(prop_cl.loc[c.CandidateID, "proposed_x"]):
            pr = prop_cl.loc[c.CandidateID]
            proposals.append({"CandidateID": c.CandidateID, "Vertebra": lv, "Ligament": lig, "Part": part, "Side": c.Side,
                              "frozen_x": c.X_mm, "frozen_y": c.Y_mm, "frozen_z": c.Z_mm, "proposed_x": pr.proposed_x, "proposed_y": pr.proposed_y,
                              "proposed_z": pr.proposed_z, "displacement_mm": pr.displacement_mm,
                              "rule": f"nearest vertex of the same vertebra and side within {cl_p95:.1f} mm of the articulating vertebra (c08)",
                              "status": "PROPOSED - NOT APPROVED - NOT USED FOR ANY EVALUATION"})
        if lig == "ITL" and tipd > itl_p95:
            v = S[lv][0]
            mid = v[:, 0].mean()
            side = np.sign(p[0] - mid)
            dt = np.linalg.norm(v - tip, axis=1)
            ok = (np.sign(v[:, 0] - mid) == side) & (dt <= itl_med)
            j = np.where(ok)[0][np.argmin(np.linalg.norm(v[ok] - p, axis=1))]
            proposals.append({"CandidateID": c.CandidateID, "Vertebra": lv, "Ligament": lig, "Part": part, "Side": "L" if side > 0 else "R",
                              "frozen_x": c.X_mm, "frozen_y": c.Y_mm, "frozen_z": c.Z_mm, "proposed_x": v[j, 0], "proposed_y": v[j, 1], "proposed_z": v[j, 2],
                              "displacement_mm": float(np.linalg.norm(v[j] - p)),
                              "rule": f"nearest vertex of the same side within {itl_med:.1f} mm (expert median) of the transverse-process tip",
                              "status": "PROPOSED - NOT APPROVED - NOT USED FOR ANY EVALUATION"})
    Q = pd.DataFrame(rows)
    Q.to_csv(O / "anatomical_qc_table.csv", index=False)
    Pp = pd.DataFrame(proposals)
    Pp.to_csv(O / "proposed_annotation_revision_NOT_APPROVED.csv", index=False)
    Q[Q.QC_status != "consistent"][["CandidateID", "Vertebra", "Ligament_provisional", "Part", "Side", "QC_status", "QC_reasons", "clinician_question"]] \
        .to_csv(O / "questionable_points_and_clinician_questions.csv", index=False)
    summ = {"candidates": len(Q), "status_counts": Q.QC_status.value_counts().to_dict(),
            "status_by_class": Q.groupby(["Ligament_provisional", "QC_status"]).size().unstack(fill_value=0).to_dict("index"),
            "surface_vertices": int(Q.surface_vertex.sum()), "side_consistent": int(Q.side_consistent.sum()),
            "in_expert_range": int(Q.in_expert_range.sum()), "mahalanobis_outliers": int(Q.mahalanobis_outlier.sum()), "mahalanobis_threshold": MAHA_THR,
            "in_calibrated_region": int(Q.in_calibrated_region.sum()), "position_rule_disagreements": int((Q.position_rule_class != Q.Ligament_provisional).sum()),
            "CL_expert_p95_mm": cl_p95, "CL_inconsistent": int(((Q.Ligament_provisional == "CL") & (Q.QC_status == "inconsistent with expert convention")).sum()),
            "CL_not_assessable_T12": int(Q.QC_reasons.str.contains("T12").sum()),
            "ITL_expert_tip_distance_mm": {"n": int(len(itl_tips)), "median": itl_med, "p95": itl_p95, "max": float(itl_tips.max())},
            "ITL_candidate_tip_distance_mm": {"median": float(Q[Q.Ligament_provisional == "ITL"].ITL_tip_distance_mm.median()),
                                             "min": float(Q[Q.Ligament_provisional == "ITL"].ITL_tip_distance_mm.min()),
                                             "max": float(Q[Q.Ligament_provisional == "ITL"].ITL_tip_distance_mm.max())},
            "ITL_inconsistent": int(((Q.Ligament_provisional == "ITL") & (Q.QC_status == "inconsistent with expert convention")).sum()),
            "proposals": len(Pp), "reference_sha256": audit["reference_revised_sha256"],
            "recommendation": ("The CL and ITL candidates follow a different attachment convention from the Expert-Annotated Dataset; without "
                               "independent clinical confirmation the Experimental Dataset remains a secondary, exploratory consistency analysis.")}
    write_json(O / "anatomical_qc_summary.json", summ)
    figures(Q, Pp, S, thr, cl_p95, itl_p95)
    print(json.dumps({k: v for k, v in summ.items() if k != "status_by_class"}, indent=1))
    print(pd.DataFrame(summ["status_by_class"]).T.to_string())


def figures(Q, Pp, S, thr, cl_p95, itl_p95):
    import pyvista  # noqa: F401  (off-screen rendering through figstyle)
    from matplotlib.colors import to_rgb
    # (1) every vertebra: posterior by class, posterior and left lateral by QC status
    imgs = []
    for lv in LEVELS:
        v, f = S[lv]
        q = Q[Q.Vertebra == lv]
        by_class = [{"kind": "spheres", "points": q[q.Ligament_provisional == l][["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": fs.CLASS[l], "size": 26}
                    for l in CLASSES if (q.Ligament_provisional == l).any()]
        by_qc = [{"kind": QC_KIND[s][0], "points": q[q.QC_status == s][["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": c, "size": 26, "edge": 3.0}
                 for s, c in QC_COL.items() if (q.QC_status == s).any()]
        imgs.append([fs.render(v, f, "posterior", by_class, zoom=1.2, size=(1100, 900)), fs.render(v, f, "posterior", by_qc, zoom=1.2, size=(1100, 900)),
                     fs.render(v, f, "left", by_qc, zoom=1.2, size=(1100, 900))])
    fig, axs = plt.subplots(5, 3, figsize=(7.2, 9.4))
    for i, lv in enumerate(LEVELS):
        for j, title in enumerate(("posterior view, provisional class", "posterior view, QC status", "left lateral view, QC status")):
            fs.show(axs[i, j], imgs[i][j])
            if i == 0:
                axs[i, j].set_title(title, fontsize=7)
        axs[i, 0].text(-0.04, 0.5, lv, transform=axs[i, 0].transAxes, fontsize=8, fontweight="bold", rotation=90, va="center", ha="right")
    h = [Line2D([], [], ls="", marker="o", color=fs.CLASS[l], markersize=4.5, label=l) for l in CLASSES]
    h += [Line2D([], [], ls="", marker=QC_KIND[s][1], color=c, markeredgecolor="#555555", markeredgewidth=0.4, markersize=4.5, label=s) for s, c in QC_COL.items()]
    fig.legend(handles=h, loc="lower center", ncol=10, fontsize=5.6, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.97, bottom=0.04, wspace=0.03, hspace=0.04)
    fs.save(fig, FIG, "fig_s_anatomical_review")
    plt.close(fig)
    # (2) CL and ITL close-ups: facet-margin band (within the expert 95th percentile of the articulating vertebra) and
    #     transverse-process tip region (within the expert 95th percentile of the tip), frozen candidates, proposals
    order = ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]
    panels = []
    for lv in ("L2", "L3", "L4"):
        v, f = S[lv]
        q = Q[(Q.Vertebra == lv) & (Q.Ligament_provisional == "CL")]
        nb = [order[order.index(lv) - 1], order[order.index(lv) + 1]]
        dmin = np.full(len(v), np.inf)
        for n in nb:
            if n in S:
                dmin = np.minimum(dmin, cKDTree(S[n][0]).query(v)[0])
        rgb = np.tile(np.array(to_rgb(fs.BONE)), (len(v), 1))
        rgb[dmin <= cl_p95] = 0.35 * rgb[dmin <= cl_p95] + 0.65 * np.array(to_rgb("#6a8fd8"))
        pp = Pp[(Pp.Vertebra == lv) & (Pp.Ligament == "CL")]
        lay = [{"kind": "spheres", "points": q[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": QC_COL["inconsistent with expert convention"], "size": 30},
               {"kind": "cubes", "points": pp[["proposed_x", "proposed_y", "proposed_z"]].to_numpy(), "color": "#1b7a3a", "edge": 2.4}]
        foc = q[["X_mm", "Y_mm", "Z_mm"]].to_numpy().mean(0)
        panels.append((f"CL, {lv}: {len(q)} candidates", fs.render(v, f, "posterior", lay, zoom=2.0, focal=foc, size=(1100, 900), vertex_rgb=(rgb * 255).astype(np.uint8))))
    for lv in ("L2", "L3", "L4"):
        v, f = S[lv]
        q = Q[(Q.Vertebra == lv) & (Q.Ligament_provisional == "ITL")]
        mid = v[:, 0].mean()
        rgb = np.tile(np.array(to_rgb(fs.BONE)), (len(v), 1))
        for sgn in (-1, 1):
            tip = v[np.argmax(sgn * (v[:, 0] - mid))]
            m = (np.linalg.norm(v - tip, axis=1) <= itl_p95) & (np.sign(v[:, 0] - mid) == sgn)
            rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(to_rgb("#6a8fd8"))
        pp = Pp[(Pp.Vertebra == lv) & (Pp.Ligament == "ITL")]
        lay = [{"kind": "spheres", "points": q[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), "color": QC_COL["inconsistent with expert convention"], "size": 30},
               {"kind": "cubes", "points": pp[["proposed_x", "proposed_y", "proposed_z"]].to_numpy(), "color": "#1b7a3a", "edge": 2.4}]
        for L in lay:
            L["size"], L["edge"] = 40, 3.2
        panels.append((f"ITL, {lv}: {len(q)} candidates (superior view)", fs.render(v, f, "superior", lay, zoom=1.1, size=(1300, 1000), vertex_rgb=(rgb * 255).astype(np.uint8))))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (t, im) in zip(axs.ravel(), panels):
        fs.show(ax, im)
        ax.set_title(t, fontsize=7)
    h = [Line2D([], [], ls="", marker="o", color=QC_COL["inconsistent with expert convention"], markersize=5, label="frozen candidate (evaluation reference)"),
         Line2D([], [], ls="", marker="s", color="#1b7a3a", markersize=5, label="proposed position (not approved, not used)"),
         Line2D([], [], ls="", marker="s", color="#6a8fd8", markersize=6, label=f"CL: within {cl_p95:.1f} mm of the articulating vertebra; ITL: within {itl_p95:.1f} mm of the tip")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.12, wspace=0.03, hspace=0.12)
    fs.save(fig, FIG, "fig_s_cl_itl_closeups")
    plt.close(fig)


if __name__ == "__main__":
    main()
