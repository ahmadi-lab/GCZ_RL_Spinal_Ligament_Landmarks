"""C03 - Independent audit of the 69 candidate landmarks of the Experimental Dataset against anatomy and against the
expert annotations of the Expert-Annotated Dataset (14 lumbar vertebrae of S01-S03). Nothing is moved or relabeled.

1. Side and part labels against the coordinates (LPS: +x left, +z superior), with the convention verified on the
   expert annotation files (CL_S_L, CL_I_R, ITL_L, ...).
2. CL (facet joint capsule): distance of each CL candidate to the neighboring vertebra it articulates with (superior
   part: cranial neighbor; inferior part: caudal neighbor), compared with the same distance for every expert CL point
   of the training vertebrae whose neighbor exists; ITL candidates and expert ITL points as a control.
3. Normalized position (x_n, y_n, z_n on the vertebra's bounding box; u = |x_n - 0.5|) of each candidate against the
   2.5-97.5 percentile range of the expert points of the same class and part.
4. Dependence: candidates derived from the same spring location or from the two ends of the same spring.
Outputs: outputs/c03_label_audit/{candidate_audit.csv, expert_reference_ranges.csv, label_audit_summary.json}
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import LEVELS, OUT, out_dir, write_json

import cases  # noqa: E402
from data_io import RAW_ROOT, landmark_files, read_markup  # noqa: E402

O = out_dir("c03_label_audit")
SUBJ = {"S01": "Verse005", "S02": "Verse561", "S03": "Verse581"}
ORDER = ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]


def norm(p, v):
    lo, hi = v.min(0), v.max(0)
    return (p - lo) / (hi - lo)


def expert_points():
    """Every expert point of the 14 training lumbar vertebrae with class, part, side, normalized position, and the
    distance to the neighbor it should articulate with (CL) or to the nearest neighbor (others)."""
    rows = []
    for code, pat in SUBJ.items():
        V = {lv: cases.mesh(pat, lv, "vtk") for lv in LEVELS}
        T = {lv: cKDTree(v) for lv, v in V.items() if v is not None}
        for lv, v in V.items():
            if v is None:
                continue
            files = landmark_files(pat, lv)
            for lig, fl in files.items():
                for f in fl:
                    m = re.search(rf"_{lig}(_[ISLR])?(_[LR])?(_\d+)?\.mrk\.json$", f.name)
                    tags = f.name.split(f"_{lv}_{lig}")[-1].replace(".mrk.json", "").strip("_").split("_")
                    part = next((t for t in tags if t in ("S", "I")), "")
                    side = next((t for t in tags if t in ("L", "R")), "")
                    pts = read_markup(f)
                    if pts is None or m is None:
                        continue
                    for p in pts:
                        n = norm(p, v)
                        i = ORDER.index(lv)
                        cran, caud = ORDER[i - 1], ORDER[i + 1]
                        d_cran = float(T[cran].query(p)[0]) if cran in T else np.nan
                        d_caud = float(T[caud].query(p)[0]) if caud in T else np.nan
                        rows.append({"subject": code, "level": lv, "ligament": lig, "part": part, "side": side, "x": p[0], "y": p[1], "z": p[2],
                                     "x_n": n[0], "y_n": n[1], "z_n": n[2], "u": abs(n[0] - 0.5), "x_minus_mid_mm": p[0] - v[:, 0].mean(),
                                     "d_cranial_neighbor_mm": d_cran, "d_caudal_neighbor_mm": d_caud})
    return pd.DataFrame(rows)


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    V = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) for lv in LEVELS}
    T = {lv: cKDTree(v) for lv, v in V.items()}
    ex = expert_points()
    ex.to_csv(O / "expert_points_training.csv", index=False)
    # 1. side convention on the expert files: '_L' points should have x above the vertebra's mean x (+x = left in LPS)
    lr = ex[ex.side.isin(["L", "R"])]
    conv_ok = float(((lr.side == "L") == (lr.x_minus_mid_mm > 0)).mean() * 100)
    sup_inf = ex[(ex.ligament == "CL") & ex.part.isin(["S", "I"])].groupby("part").z_n.median().to_dict()
    # candidates
    rows = []
    for c in ref.itertuples():
        v = V[c.Vertebra]
        p = np.array([c.X_mm, c.Y_mm, c.Z_mm])
        n = norm(p[None], v)[0]
        i = ORDER.index(c.Vertebra)
        cran, caud = ORDER[i - 1], ORDER[i + 1]
        d_cran = float(T[cran].query(p)[0]) if cran in T else np.nan
        d_caud = float(T[caud].query(p)[0]) if caud in T else np.nan
        side = c.Side if isinstance(c.Side, str) else (c.Part if c.Ligament == "ITL" else "")
        part = c.Part if isinstance(c.Part, str) and c.Part in ("S", "I") else ""
        xm = p[0] - v[:, 0].mean()
        g = ex[(ex.ligament == c.Ligament) & ((ex.part == part) if part else True)]
        rng = {k: (g[k].quantile(0.025), g[k].quantile(0.975)) for k in ("u", "y_n", "z_n")}
        inside = {k: bool(rng[k][0] <= v_ <= rng[k][1]) for k, v_ in (("u", abs(n[0] - 0.5)), ("y_n", n[1]), ("z_n", n[2]))}
        art = d_cran if part == "S" else (d_caud if part == "I" else np.nanmin([d_cran, d_caud]))
        rows.append({"CandidateID": c.CandidateID, "level": c.Vertebra, "ligament": c.Ligament, "part": part, "side_label": side,
                     "x_minus_mid_mm": xm, "side_consistent": (side == "L") == (xm > 0) if side in ("L", "R") else None,
                     "x_n": n[0], "y_n": n[1], "z_n": n[2], "u": abs(n[0] - 0.5),
                     "u_in_expert_range": inside["u"], "y_n_in_expert_range": inside["y_n"], "z_n_in_expert_range": inside["z_n"],
                     "all_in_expert_range": all(inside.values()),
                     "d_cranial_neighbor_mm": d_cran, "d_caudal_neighbor_mm": d_caud, "d_articulating_neighbor_mm": art,
                     "orig_location_class": c.orig_location_class_a03, "displacement_mm": c.displacement_from_spring_endpoint_mm,
                     "ObjectId": c.ObjectId, "Endpoint": c.Endpoint, "orig_LocationID": c.orig_LocationID})
    A = pd.DataFrame(rows)
    A.to_csv(O / "candidate_audit.csv", index=False)
    # reference ranges of the expert points
    R = ex.groupby(["ligament", "part"]).agg(n=("x", "size"), u_lo=("u", lambda s: s.quantile(.025)), u_hi=("u", lambda s: s.quantile(.975)),
                                             y_lo=("y_n", lambda s: s.quantile(.025)), y_hi=("y_n", lambda s: s.quantile(.975)),
                                             z_lo=("z_n", lambda s: s.quantile(.025)), z_hi=("z_n", lambda s: s.quantile(.975))).reset_index()
    R.to_csv(O / "expert_reference_ranges.csv", index=False)
    exCL = ex[(ex.ligament == "CL") & ex.part.isin(["S", "I"])].copy()
    exCL["d_art"] = np.where(exCL.part == "S", exCL.d_cranial_neighbor_mm, exCL.d_caudal_neighbor_mm)
    exITL = ex[ex.ligament == "ITL"].copy()
    exITL["d_near"] = exITL[["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1)
    cl, itl = A[A.ligament == "CL"], A[A.ligament == "ITL"]

    def q(s):
        s = s.dropna()
        return {"n": int(len(s)), "median": round(float(s.median()), 2), "p5": round(float(s.quantile(.05)), 2), "p95": round(float(s.quantile(.95)), 2),
                "max": round(float(s.max()), 2)} if len(s) else None

    dep = ref.groupby("ObjectId").CandidateID.apply(list)
    summ = {
        "side_convention_on_expert_files_pct": conv_ok,
        "candidates_with_side_label": int(A.side_consistent.notna().sum()),
        "side_label_consistent_with_coordinates": int(A.side_consistent.fillna(False).sum()),
        "side_inconsistent": A[A.side_consistent == False].CandidateID.tolist(),  # noqa: E712
        "expert_CL_median_z_n_by_part": sup_inf,
        "CL_candidates": int(len(cl)), "CL_superior": int((cl.part == "S").sum()), "CL_inferior": int((cl.part == "I").sum()),
        "CL_candidate_distance_to_articulating_neighbor_mm": q(cl.d_articulating_neighbor_mm),
        "CL_candidates_without_neighbor_in_model": cl[cl.d_articulating_neighbor_mm.isna()].CandidateID.tolist(),
        "expert_CL_distance_to_articulating_neighbor_mm": q(exCL.d_art),
        "CL_candidates_within_expert_p95_of_neighbor_distance": int((cl.d_articulating_neighbor_mm <= exCL.d_art.quantile(.95)).sum()),
        "ITL_candidate_distance_to_nearest_neighbor_mm": q(itl[["d_cranial_neighbor_mm", "d_caudal_neighbor_mm"]].min(axis=1)),
        "expert_ITL_distance_to_nearest_neighbor_mm": q(exITL.d_near),
        "normalized_position_in_expert_range_by_class": A.groupby("ligament").all_in_expert_range.agg(["sum", "size"]).astype(int).to_dict("index"),
        "CL_out_of_expert_range": cl[~cl.all_in_expert_range][["CandidateID", "u", "y_n", "z_n"]].round(3).to_dict("records"),
        "dependence": {"spring_locations_used": int(ref.orig_LocationID.nunique()), "candidates": int(len(ref)),
                       "locations_with_two_candidates": ref.groupby("orig_LocationID").CandidateID.apply(list)[lambda s: s.str.len() > 1].to_dict(),
                       "springs_with_both_ends_as_candidates": int((dep.str.len() > 1).sum()),
                       "candidates_on_such_springs": int(dep[dep.str.len() > 1].str.len().sum())},
    }
    write_json(O / "label_audit_summary.json", summ)
    print(json.dumps(summ, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
