"""C10 - Independent verification and freeze record of the Experimental Dataset reference (69 candidate landmarks).

Checks every candidate with its exact stored coordinates, without moving or relabeling anything:
  identity      the frozen reference (b01_revised/reference_revised.csv) has the checksum recorded before scoring, and
                every candidate has exactly the coordinates and the provisional class, part, and side of the agreed
                colored-X package (ANSYS_points_X_only.csv); the obsolete spring endpoints are not the reference
  vertebra      the nearest reconstructed outer surface is the candidate's own vertebra, and the candidate is a vertex
                of that surface
  side          left/right label against the x coordinate relative to the vertebra midline (+x = left, LPS)
  part          superior/inferior label against the normalized height z_n of the vertebra (reported, not enforced:
                CL and ISL parts refer to the articular and spinous processes, not to the body height)
  duplicates    pairwise distances within a vertebra; candidates derived from the same spring location
  class         agreement with the position rule (b01); label audit of CL and ITL (c03: distance of CL to the
                articulating vertebra, ITL normalized range); these are recorded as uncertainty flags
Writes outputs/c10_reference_verification/{candidate_checks.csv, reference_freeze.json}; exit 1 if an identity,
vertebra, side, or duplicate check fails.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, sha256, write_json

O = out_dir("c10_reference_verification")
PKG = Path(os.environ.get("GCZRL_CANDIDATES", Path(__file__).resolve().parent / "ansys_candidates"))   # not redistributed


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    pkg = pd.read_csv(PKG / "ANSYS_points_X_only.csv")
    aud = pd.read_csv(OUT / "c03_label_audit" / "candidate_audit.csv").set_index("CandidateID")
    ref_sha = sha256(OUT / "b01_revised" / "reference_revised.csv")
    res = {"reference_sha256": ref_sha, "reference_sha256_recorded_before_scoring": audit["reference_revised_sha256"],
           "reference_unchanged_since_freeze": ref_sha == audit["reference_revised_sha256"],
           "package_files_sha256": {p.name: sha256(p) for p in sorted(PKG.glob("*.csv")) + [PKG / "README.txt"]},
           "package_files_match_b01_inputs": all(sha256(PKG / k) == v for k, v in audit["inputs"].items())}
    # identity: same rows, same coordinates (bitwise as read), same provisional labels
    key = ["Vertebra", "ObjectId", "Endpoint"]
    m = ref.merge(pkg, on=key, how="outer", suffixes=("", "_pkg"), indicator=True)
    res["rows"] = {"reference": len(ref), "package": len(pkg), "matched": int((m._merge == "both").sum())}
    both = m[m._merge == "both"]
    # b01 maps the package coordinates with the identity frame (p @ R.T + t, R = I, t = 0): round-off of at most a few 1e-14 mm
    dmax = max(float(np.abs(both[f"{c}_mm"].to_numpy() - both[f"{c}_mm_pkg"].to_numpy()).max()) for c in "XYZ")
    res["max_coordinate_difference_to_package_mm"] = dmax
    res["coordinates_identical_to_package"] = bool(dmax < 1e-9)
    lab = lambda s: s.fillna("").astype(str)  # noqa: E731
    res["labels_identical_to_package"] = bool((lab(both.Ligament) == lab(both.Ligament_provisional)).all() and (lab(both.Part) == lab(both.Part_provisional)).all()
                                              and (lab(both.Side) == lab(both.Side_provisional)).all())
    res["proposed_class_equals_provisional_class"] = bool((ref.ProposedLigament == ref.Ligament).all())
    res["not_the_spring_endpoints"] = {"min_displacement_mm": round(float(ref.displacement_from_spring_endpoint_mm.min()), 3),
                                       "all_displaced": bool((ref.displacement_from_spring_endpoint_mm > 0.5).all())}
    # vertebra membership and surface vertex
    rows = []
    surf = {lv: trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False) for lv in LEVELS}
    trees = {lv: cKDTree(np.asarray(s.vertices)) for lv, s in surf.items()}
    mid = {lv: float(np.asarray(s.vertices)[:, 0].mean()) for lv, s in surf.items()}
    zr = {lv: (float(np.asarray(s.vertices)[:, 2].min()), float(np.asarray(s.vertices)[:, 2].max())) for lv, s in surf.items()}
    for c in ref.itertuples():
        p = np.array([c.X_mm, c.Y_mm, c.Z_mm])
        d = {lv: float(t.query(p)[0]) for lv, t in trees.items()}
        own = d[c.Vertebra]
        other = min(v for k, v in d.items() if k != c.Vertebra)
        side = c.Side if isinstance(c.Side, str) else (c.Part if c.Part in ("L", "R") else "")   # ITL carries its side as part
        dx = c.X_mm - mid[c.Vertebra]
        z_n = (c.Z_mm - zr[c.Vertebra][0]) / (zr[c.Vertebra][1] - zr[c.Vertebra][0])
        part = c.Part if c.Part in ("S", "I") else ""
        same = ref[(ref.Vertebra == c.Vertebra) & (ref.CandidateID != c.CandidateID)]
        dmin = float(np.min(np.linalg.norm(same[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float) - p, axis=1)))
        a = aud.loc[c.CandidateID]
        flags = []
        if c.position_rule_class != c.ProposedLigament:
            flags.append(f"position rule suggests {c.position_rule_class}")
        if c.ProposedLigament == "CL" and np.isfinite(a.d_articulating_neighbor_mm) and a.d_articulating_neighbor_mm > 3.1:
            flags.append(f"CL {a.d_articulating_neighbor_mm:.1f} mm from the articulating vertebra (expert 95th percentile 3.1 mm)")
        if c.ProposedLigament == "CL" and not np.isfinite(a.d_articulating_neighbor_mm):
            flags.append("CL: articulating vertebra not in the model")
        if c.ProposedLigament in ("CL", "ITL") and not bool(a.all_in_expert_range):
            flags.append("outside the normalized range of the expert points of its class")
        if c.orig_LocationID in [k for k, v in audit["candidates_per_original_location"].items()]:
            flags.append("shares its spring location with another candidate")
        rows.append({"CandidateID": c.CandidateID, "vertebra": c.Vertebra, "class": c.ProposedLigament, "part": part, "side": side,
                     "x_mm": c.X_mm, "y_mm": c.Y_mm, "z_mm": c.Z_mm, "distance_to_own_surface_vertex_mm": own, "distance_to_other_vertebra_mm": other,
                     "own_vertebra_nearest": own < other, "is_surface_vertex": own < 1e-6,
                     "x_minus_midline_mm": dx, "side_consistent": (side == "") or ((dx > 0) == (side == "L")), "z_n": z_n,
                     "part_vs_height": "" if part not in ("S", "I") else ("consistent" if (z_n >= 0.5) == (part == "S") else "opposite half"),
                     "nearest_candidate_same_vertebra_mm": dmin, "position_rule_class": c.position_rule_class,
                     "d_articulating_vertebra_mm": a.d_articulating_neighbor_mm, "in_expert_normalized_range": bool(a.all_in_expert_range),
                     "uncertainty_flags": "; ".join(flags)})
    C = pd.DataFrame(rows)
    C.to_csv(O / "candidate_checks.csv", index=False)
    res.update({
        "own_vertebra_nearest": int(C.own_vertebra_nearest.sum()), "surface_vertices": int(C.is_surface_vertex.sum()),
        "side_labels": int((C.side != "").sum()), "side_consistent": int(C[C.side != ""].side_consistent.sum()),
        "min_distance_between_candidates_mm": round(float(C.nearest_candidate_same_vertebra_mm.min()), 3),
        "part_vs_height": C[C.part_vs_height != ""].groupby(["class", "part_vs_height"]).size().rename("n").reset_index().to_dict("records"),
        "position_rule_disagreements": C[C["class"] != C.position_rule_class][["CandidateID", "class", "position_rule_class"]].to_dict("records"),
        "candidates_with_uncertainty_flags": int((C.uncertainty_flags != "").sum()),
        "uncertainty_by_class": C[C.uncertainty_flags != ""].groupby("class").size().to_dict(),
        "cl_far_from_articulating_vertebra": int(C["class"].eq("CL").mul(C.d_articulating_vertebra_mm > 3.1).sum()),
        "itl_outside_expert_range": int((C["class"].eq("ITL") & ~C.in_expert_normalized_range).sum()),
        "counts_by_class": C["class"].value_counts().to_dict(), "counts_by_vertebra": C.vertebra.value_counts().sort_index().to_dict(),
        "surfaces_sha256": {f"{lv}_outer_recon.stl": sha256(OUT / "a01_audit" / f"{lv}_outer_recon.stl") for lv in LEVELS},
        "checked_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "statement": "No candidate was moved, relabeled, or removed. Proximity to transferred expert footprints is not independent expert agreement."})
    ok = (res["reference_unchanged_since_freeze"] and res["package_files_match_b01_inputs"] and res["rows"]["matched"] == 69 == len(ref) == len(pkg)
          and res["coordinates_identical_to_package"] and res["labels_identical_to_package"] and res["own_vertebra_nearest"] == 69
          and res["surface_vertices"] == 69 and res["side_consistent"] == res["side_labels"] and res["min_distance_between_candidates_mm"] > 2.0)
    res["all_identity_checks_ok"] = bool(ok)
    write_json(O / "reference_freeze.json", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("part_vs_height", "position_rule_disagreements")}, indent=1))
    print(pd.DataFrame(res["part_vs_height"]).to_string(index=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
