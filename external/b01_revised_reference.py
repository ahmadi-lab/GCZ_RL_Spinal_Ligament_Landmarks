"""B01 - Audit of the revised ANSYS candidate landmarks (colored crosses, package of 2026-11-24) and the
reference set built from them, frozen and hashed before scoring.

Checks: identical content of the two CSV exports; vertebra association (own surface nearest); linkage to the
original spring endpoints (ObjectId, Endpoint) and displacement from them; duplicates at several tolerances;
groups of candidates derived from one original location; exact distance to the reconstructed outer surface;
provisional class, part, and side; agreement of the provisional class with the anatomical position rule of a03.
The predictions (a06) do not depend on any reference and are not read here.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from common import BASE, FINAL, MS_DIR, LEVELS, OUT, out_dir, point_triangle_distance, sha256, winding_number, write_json
from a03_reference import classify

O = out_dir("b01_revised")
import os  # noqa: E402
# revised candidate package ANSYS_Crosses_Only_20261124 (not redistributed; see README.md)
PKG = Path(os.environ.get("GCZRL_CANDIDATES", Path(__file__).resolve().parent / "ansys_candidates"))


def main():
    pts = pd.read_csv(PKG / "ANSYS_points_X_only.csv")
    xyz = pd.read_csv(PKG / "ANSYS_xyz_only.csv")
    res = {"inputs": {f: sha256(PKG / f) for f in ("ANSYS_points_X_only.csv", "ANSYS_xyz_only.csv", "README.txt")},
           "n_rows": len(pts),
           "xyz_export_identical": bool(np.allclose(pts[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), xyz[["X_mm", "Y_mm", "Z_mm"]].to_numpy(), atol=0)
                                        and (pts.Vertebra.to_numpy() == xyz.Vertebra.to_numpy()).all()),
           "status_values": pts.annotation_status.unique().tolist(), "label_values": pts.Dataset_Label.unique().tolist()}
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    springs = pd.read_csv(OUT / "a01_audit" / "springs_all.csv")
    ivep = pd.read_csv(OUT / "a01_audit" / "intervertebral_endpoints.csv")
    oldref = pd.read_csv(OUT / "a03_reference" / "reference_frozen.csv")
    meshes = {lv: trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False) for lv in LEVELS}
    rows = []
    for i, r in pts.iterrows():
        p = np.array([r.X_mm, r.Y_mm, r.Z_mm]) @ R.T + t
        sp = springs[springs.ObjectId == r.ObjectId]
        assert len(sp) == 1
        sp = sp.iloc[0]
        k = int(r.Endpoint)
        orig = np.array([sp[f"X{k}_mm"], sp[f"Y{k}_mm"], sp[f"Z{k}_mm"]])
        orig_level = sp["RefLevel"] if k == 1 else sp["MobLevel"]
        loc = ivep[(ivep.ObjectId == r.ObjectId) & (ivep.Endpoint == k)]
        loc_id = loc.LocationID.iloc[0] if len(loc) else ""
        dist = {lv: float(point_triangle_distance(p[None], meshes[lv].vertices[meshes[lv].faces])[0][0]) for lv in LEVELS}
        m = meshes[r.Vertebra]
        d_own, cp = point_triangle_distance(p[None], m.vertices[m.faces])
        wn = float(winding_number(p[None], m.vertices, m.faces)[0])
        v = m.vertices @ R.T + t
        lo, hi = v.min(0), v.max(0)
        n = (p - lo) / (hi - lo)
        rule_lab, margin = classify(abs(n[0] - 0.5), n[1])
        old_lab = oldref.set_index("LocationID").ProposedLigament.get(loc_id, "")
        rows.append({"CandidateID": f"{r.Vertebra}-X{len([x for x in rows if x['Vertebra'] == r.Vertebra]) + 1:02d}",
                     "Vertebra": r.Vertebra, "ObjectId": int(r.ObjectId), "Endpoint": k,
                     "X_mm": p[0], "Y_mm": p[1], "Z_mm": p[2], "Xs_mm": cp[0, 0], "Ys_mm": cp[0, 1], "Zs_mm": cp[0, 2],
                     "Ligament": r.Ligament_provisional, "Part": r.Part_provisional if isinstance(r.Part_provisional, str) else "",
                     "Side": r.Side_provisional if isinstance(r.Side_provisional, str) else "",
                     "spring_endpoint_level": orig_level, "orig_LocationID": loc_id, "orig_location_class_a03": old_lab,
                     "displacement_from_spring_endpoint_mm": float(np.linalg.norm(p - orig)),
                     "surface_distance_mm": float(d_own[0]), "inside_outer_surface": wn > 0.5,
                     "nearest_surface_level": min(dist, key=dist.get),
                     "x_n": n[0], "y_n": n[1], "z_n": n[2], "u_lateral": abs(n[0] - 0.5),
                     "position_rule_class": rule_lab, "ProposedLigament": r.Ligament_provisional, "rule_margin": 1.0})
    ref = pd.DataFrame(rows)
    ref["LocationID"] = ref.CandidateID
    # duplicates and linkage
    c = ref[["X_mm", "Y_mm", "Z_mm"]].to_numpy()
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    np.fill_diagonal(d, np.inf)
    dup = {f"{tol} mm": int(connected_components(coo_matrix(d <= tol))[0]) for tol in (1e-6, 0.5, 1.0, 2.0)}
    same_cls_close = [(ref.CandidateID[i], ref.CandidateID[j], round(float(d[i, j]), 2)) for i in range(len(c)) for j in range(i + 1, len(c))
                      if d[i, j] < 2.0 and ref.Vertebra[i] == ref.Vertebra[j]]
    grp = ref.groupby("orig_LocationID").CandidateID.agg(list)
    res.update({
        "vertebra_counts": ref.Vertebra.value_counts().reindex(LEVELS).to_dict(),
        "class_counts": ref.Ligament.value_counts().to_dict(),
        "class_by_level": ref.groupby(["Vertebra", "Ligament"]).size().unstack(fill_value=0).to_dict("index"),
        "part_counts": {f"{a} {b}".strip(): int(v) for (a, b), v in ref.groupby(["Ligament", "Part"]).size().items()}, "side_counts": {f"{a} {b}".strip(): int(v) for (a, b), v in ref.groupby(["Ligament", "Side"]).size().items()},
        "objectid_endpoint_unique": bool(not ref.duplicated(["ObjectId", "Endpoint"]).any()),
        "spring_endpoint_on_same_vertebra": int((ref.spring_endpoint_level == ref.Vertebra).sum()),
        "nearest_surface_is_own_vertebra": int((ref.nearest_surface_level == ref.Vertebra).sum()),
        "distinct_coordinates_at_tolerance": dup, "pairs_closer_than_2mm_same_vertebra": same_cls_close,
        "candidates_per_original_location": {k: v for k, v in grp.items() if len(v) > 1},
        "n_original_locations_used": int(ref.orig_LocationID.nunique()),
        "original_locations_not_used": sorted(set(oldref.LocationID) - set(ref.orig_LocationID)),
        "displacement_mm": ref.displacement_from_spring_endpoint_mm.describe().round(3).to_dict(),
        "surface_distance_mm": ref.surface_distance_mm.describe().round(3).to_dict(),
        "inside_outer_surface": int(ref.inside_outer_surface.sum()),
        "position_rule_agrees_with_provisional_class": int((ref.position_rule_class == ref.Ligament).sum()),
        "class_changes_vs_old_reference": ref[ref.orig_location_class_a03 != ref.Ligament][["CandidateID", "orig_location_class_a03", "Ligament"]].to_dict("records"),
    })
    pred_dir = OUT / "b02_score"
    assert not pred_dir.exists(), "the revised reference must be frozen before scoring"
    ref.to_csv(O / "reference_revised.csv", index=False)
    res["frozen_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    res["reference_revised_sha256"] = sha256(O / "reference_revised.csv")
    write_json(O / "audit.json", res)
    print(json.dumps({k: res[k] for k in ("n_rows", "xyz_export_identical", "vertebra_counts", "class_counts", "objectid_endpoint_unique",
                                          "spring_endpoint_on_same_vertebra", "nearest_surface_is_own_vertebra", "distinct_coordinates_at_tolerance",
                                          "n_original_locations_used", "displacement_mm", "surface_distance_mm", "inside_outer_surface",
                                          "position_rule_agrees_with_provisional_class")}, indent=1))
    print("pairs < 2 mm:", same_cls_close)
    print("class by level:", pd.DataFrame(res["class_by_level"]).T.to_string())


if __name__ == "__main__":
    main()
