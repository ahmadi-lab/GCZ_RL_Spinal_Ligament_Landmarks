"""A01 - Independent audit of the ANSYS spring exports and reconstruction of the vertebral surfaces.

Inputs (read only):  ansys_source_exports/ligament_coordinates.csv (raw, metres with units),
                     ligament_details.csv, ligament_merged_verified.csv,
                     vertebra_export/L*_nodes.csv, L*_elements.csv (Tet10 mesh, metres),
                     the staging outer surfaces (reference/L*_outer.stl) for comparison only.
Outputs (outputs/a01_audit/): spring and endpoint tables, unique endpoint locations, distinct
connections, reconstructed outer surfaces, mesh QC, surface-gap statistics, counts.json.
Nothing here uses GCZ/GCZ-RL predictions.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import (ANSYS, BODY_LEVEL, EXTRACTED, KIT, LEVELS, out_dir, point_triangle_distance,
                    sha256, winding_number, write_json)

OUT = out_dir("a01_audit")
EXACT_TOL_MM = 1e-6          # identical coordinates
CHECK_TOLS_MM = [0.1, 0.5, 1.0]


def parse_m(s):
    m = re.match(r"\s*([-+0-9.eE]+)\s*\[m\]", str(s))
    return float(m.group(1)) * 1000.0 if m else np.nan


# ------------------------------------------------------------------ A. spring records
def springs():
    raw = pd.read_csv(ANSYS / "ligament_coordinates.csv", encoding="utf-8-sig")
    det = pd.read_csv(ANSYS / "ligament_details.csv", encoding="utf-8-sig")
    mer = pd.read_csv(ANSYS / "ligament_merged_verified.csv", encoding="utf-8-sig")
    assert raw.ObjectId.is_unique and det.ObjectId.is_unique and mer.ObjectId.is_unique
    assert set(raw.ObjectId) == set(det.ObjectId) == set(mer.ObjectId)
    det = det.rename(columns={"SpringLength": "SpringLength_details"})
    s = det.merge(raw[["ObjectId", "ReferenceXCoordinate", "ReferenceYCoordinate", "ReferenceZCoordinate",
                       "MobileXCoordinate", "MobileYCoordinate", "MobileZCoordinate", "SpringLength"]], on="ObjectId")
    for side, k in (("Reference", 1), ("Mobile", 2)):
        for ax in "XYZ":
            s[f"{ax}{k}_mm"] = s[f"{side}{ax}Coordinate"].map(parse_m)
    s["SpringLength_mm"] = s.SpringLength.map(parse_m)
    s["EndpointDistance_mm"] = np.linalg.norm(s[["X1_mm", "Y1_mm", "Z1_mm"]].to_numpy() - s[["X2_mm", "Y2_mm", "Z2_mm"]].to_numpy(), axis=1)
    chk = s.merge(mer[["ObjectId", "X1_mm", "Y1_mm", "Z1_mm", "X2_mm", "Y2_mm", "Z2_mm"]], on="ObjectId", suffixes=("", "_staging"))
    dmax = float(np.abs(chk[[c for c in chk if c.endswith("_mm") and c[:2] in ("X1", "Y1", "Z1", "X2", "Y2", "Z2") and not c.endswith("_staging")]].to_numpy()
                        - chk[[c + "_staging" for c in ("X1_mm", "Y1_mm", "Z1_mm", "X2_mm", "Y2_mm", "Z2_mm")]].to_numpy()).max())
    s["Suppressed"] = s.Suppressed.astype(str).str.lower().eq("true")
    s["Stiffness_N_per_m"] = s.Stiffness.str.extract(r"([0-9.eE+-]+)")[0].astype(float)
    s["RefLevel"] = s.ReferenceBody.map(BODY_LEVEL)
    s["MobLevel"] = s.MobileBody.map(BODY_LEVEL)
    li = {lv: i for i, lv in enumerate(LEVELS)}

    def cat(r):
        a, b = r.RefLevel, r.MobLevel
        if isinstance(a, str) and isinstance(b, str):
            return "lumbar_intervertebral" if abs(li[a] - li[b]) == 1 else ("lumbar_same_body" if a == b else "lumbar_nonadjacent")
        if isinstance(a, str) or isinstance(b, str):
            return "lumbar_to_nonlumbar"
        return "nonlumbar"
    s["Category"] = s.apply(cat, axis=1)
    s["Reversed"] = s.apply(lambda r: r.Category == "lumbar_intervertebral" and li[r.RefLevel] > li[r.MobLevel], axis=1)
    s["NRefScope"] = s.ReferenceScopeIDs.fillna("").map(lambda x: len([t for t in str(x).split(";") if t]))
    s["NMobScope"] = s.MobileScopeIDs.fillna("").map(lambda x: len([t for t in str(x).split(";") if t]))
    keep = ["ObjectId", "Name", "Suppressed", "ReferenceBody", "MobileBody", "RefLevel", "MobLevel", "Category", "Reversed",
            "Stiffness", "Stiffness_N_per_m", "X1_mm", "Y1_mm", "Z1_mm", "X2_mm", "Y2_mm", "Z2_mm", "SpringLength_mm",
            "EndpointDistance_mm", "NRefScope", "NMobScope", "ReferenceScopeIDs", "MobileScopeIDs",
            "ReferenceScopingMethod", "MobileScopingMethod"]
    return s[keep].copy(), dmax, mer


def endpoints(s):
    rows = []
    for _, r in s.iterrows():
        for k, side, other in ((1, "Reference", "Mobile"), (2, "Mobile", "Reference")):
            lv = r[f"{'Ref' if k == 1 else 'Mob'}Level"]
            z_other = r[f"Z{3 - k}_mm"]
            rows.append({"ObjectId": r.ObjectId, "Endpoint": k, "Side": side, "Body": r[f"{side}Body"],
                         "Vertebra": lv if isinstance(lv, str) else "", "OtherBody": r[f"{other}Body"],
                         "Category": r.Category, "Stiffness": r.Stiffness, "Stiffness_N_per_m": r.Stiffness_N_per_m,
                         "Suppressed": r.Suppressed, "X_mm": r[f"X{k}_mm"], "Y_mm": r[f"Y{k}_mm"], "Z_mm": r[f"Z{k}_mm"],
                         "CranialEnd": bool(r[f"Z{k}_mm"] > z_other), "NScope": r["NRefScope" if k == 1 else "NMobScope"],
                         "ScopeIDs": r[f"{side}ScopeIDs"]})
    return pd.DataFrame(rows)


def group_locations(ep, tol):
    """Connected groups of endpoints closer than tol (per vertebra)."""
    gid = np.full(len(ep), -1)
    nxt = 0
    for lv in LEVELS:
        idx = np.where(ep.Vertebra.to_numpy() == lv)[0]
        if not len(idx):
            continue
        p = ep.iloc[idx][["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
        d = np.linalg.norm(p[:, None] - p[None], axis=2)
        a = coo_matrix(d <= tol)
        n, lab = connected_components(a, directed=False)
        gid[idx] = lab + nxt
        nxt += n
    return gid


# ------------------------------------------------------------------ B. surfaces from Tet10
CORNER_PAIRS = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]   # ANSYS SOLID187 mid-node order M..R
# faces as (corner a, b, c, mid ab, mid bc, mid ca, opposite corner), corner order arbitrary here
FACES = [(0, 1, 2, 4, 5, 6, 3), (0, 1, 3, 4, 8, 7, 2), (1, 2, 3, 5, 9, 8, 0), (2, 0, 3, 6, 7, 9, 1)]


def reconstruct(level):
    n = pd.read_csv(EXTRACTED / "vertebra_export" / f"{level}_nodes.csv")
    e = pd.read_csv(EXTRACTED / "vertebra_export" / f"{level}_elements.csv")
    assert n.NodeID.is_unique and e.ElementID.is_unique and (e.Type == "kTet10").all()
    xyz = n[["X_m", "Y_m", "Z_m"]].to_numpy(float) * 1000.0
    pos = pd.Index(n.NodeID.to_numpy())
    allnodes = np.array([list(map(int, t.split(";"))) for t in e.AllNodes])
    corners = np.array([list(map(int, t.split(";"))) for t in e.CornerNodes])
    assert np.array_equal(allnodes[:, :4], corners)
    a = pos.get_indexer(allnodes.ravel()).reshape(allnodes.shape)
    assert a.min() >= 0
    # mid-node ordering check: distance of node 4+i to the midpoint of its corner pair
    mid = np.stack([xyz[a[:, i]] * 0.5 + xyz[a[:, j]] * 0.5 for i, j in CORNER_PAIRS], 1)
    dev = np.linalg.norm(xyz[a[:, 4:]] - mid, axis=2)
    edge = np.stack([np.linalg.norm(xyz[a[:, i]] - xyz[a[:, j]], axis=1) for i, j in CORNER_PAIRS], 1)
    rel_dev = dev / edge
    # boundary faces: faces whose corner triple occurs once
    f = np.concatenate([a[:, list(fc)] for fc in FACES])
    key = np.sort(f[:, :3], axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    assert cnt.max() <= 2, "non-manifold face shared by more than two elements"
    b = f[cnt[inv] == 1]
    # outward orientation: normal must point away from the opposite corner
    p0, p1, p2, popp = xyz[b[:, 0]], xyz[b[:, 1]], xyz[b[:, 2]], xyz[b[:, 6]]
    nrm = np.cross(p1 - p0, p2 - p0)
    flip = np.einsum("ij,ij->i", nrm, (p0 + p1 + p2) / 3 - popp) < 0
    bb = b.copy()
    bb[flip] = b[flip][:, [0, 2, 1, 5, 4, 3, 6]]       # swap corners b<->c and mids ab<->ca
    # quadratic -> 4 linear triangles (mid-edge nodes included); corner-only linear surface for comparison
    c0, c1, c2, m01, m12, m20 = (bb[:, i] for i in range(6))
    quad_tris = np.concatenate([np.stack([c0, m01, m20], 1), np.stack([m01, c1, m12], 1),
                                np.stack([m20, m12, c2], 1), np.stack([m01, m12, m20], 1)])
    lin_tris = np.stack([c0, c1, c2], 1)
    return xyz, quad_tris, lin_tris, dict(nodes=len(n), elements=len(e), boundary_faces=len(b),
                                          flipped_faces=int(flip.sum()),
                                          midnode_rel_deviation_median=float(np.median(rel_dev)),
                                          midnode_rel_deviation_max=float(rel_dev.max()))


def mesh_qc(m: trimesh.Trimesh):
    edges = m.edges_sorted
    _, ecnt = np.unique(edges, axis=0, return_counts=True)
    areas = m.area_faces
    el = np.linalg.norm(m.vertices[m.edges_unique[:, 0]] - m.vertices[m.edges_unique[:, 1]], axis=1)
    return dict(vertices=len(m.vertices), triangles=len(m.faces), watertight=bool(m.is_watertight),
                winding_consistent=bool(m.is_winding_consistent), edges_not_shared_by_two=int((ecnt != 2).sum()),
                euler_characteristic=int(m.euler_number), degenerate_triangles=int((areas < 1e-10).sum()),
                duplicate_faces=int(len(m.faces) - len(np.unique(np.sort(m.faces, axis=1), axis=0))),
                volume_mm3=float(m.volume), area_mm2=float(m.area), vertex_density_per_cm2=float(len(m.vertices) / (m.area / 100)),
                edge_length_mm_median=float(np.median(el)), edge_length_mm_min=float(el.min()), edge_length_mm_max=float(el.max()),
                bounds_mm=m.bounds.tolist())


def components(verts, tris):
    nv = len(verts)
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv)), directed=False)
    used = np.unique(tris)
    comps = []
    for c in np.unique(lab[used]):
        ft = tris[lab[tris[:, 0]] == c]
        m = trimesh.Trimesh(verts, ft, process=False)
        m.remove_unreferenced_vertices()
        comps.append(m)
    return sorted(comps, key=lambda m: abs(m.volume), reverse=True)


def main():
    s, dmax, mer = springs()
    ep = endpoints(s)
    counts = {"springs": len(s), "suppressed_springs": int(s.Suppressed.sum()),
              "unique_names": int(s.Name.nunique()), "endpoints": len(ep),
              "raw_vs_staging_coordinate_max_abs_diff_mm": dmax,
              "spring_length_vs_endpoint_distance_max_abs_diff_mm": float((s.SpringLength_mm - s.EndpointDistance_mm).abs().max()),
              "categories": s.Category.value_counts().to_dict(),
              "intervertebral_by_level_pair": s[s.Category == "lumbar_intervertebral"].groupby(["RefLevel", "MobLevel"]).size().rename(lambda x: x).to_dict(),
              "reversed_intervertebral": int(s.Reversed.sum()),
              "staging_CandidateLumbarPair_true": int(mer.CandidateLumbarPair.sum()),
              "scoping_methods": sorted(set(s.ReferenceScopingMethod) | set(s.MobileScopingMethod)),
              "stiffness_values_N_per_m": sorted(s.Stiffness_N_per_m.unique().tolist())}
    counts["intervertebral_by_level_pair"] = {f"{a}-{b}": int(v) for (a, b), v in s[s.Category == "lumbar_intervertebral"].groupby(["RefLevel", "MobLevel"]).size().items()}
    # springs the staging flag and our category disagree on
    cand = mer.set_index("ObjectId").CandidateLumbarPair
    s["StagingCandidateLumbarPair"] = s.ObjectId.map(cand)
    dis = s[(s.Category == "lumbar_intervertebral") != s.StagingCandidateLumbarPair]
    counts["category_vs_staging_flag_disagreements"] = dis[["ObjectId", "ReferenceBody", "MobileBody", "Category", "StagingCandidateLumbarPair",
                                                             "Stiffness", "X1_mm", "Y1_mm", "Z1_mm", "X2_mm", "Y2_mm", "Z2_mm"]].to_dict("records")
    s.to_csv(OUT / "springs_all.csv", index=False, encoding="utf-8")
    ep.to_csv(OUT / "endpoints_all.csv", index=False, encoding="utf-8")

    # ---- endpoint locations on lumbar bodies from intervertebral springs
    iv = ep[(ep.Category == "lumbar_intervertebral") & ~ep.Suppressed].reset_index(drop=True)
    iv["LocExact"] = group_locations(iv, EXACT_TOL_MM)
    for t in CHECK_TOLS_MM:
        iv[f"Loc_{t}mm"] = group_locations(iv, t)
    loc = (iv.groupby("LocExact").agg(Vertebra=("Vertebra", "first"), X_mm=("X_mm", "first"), Y_mm=("Y_mm", "first"),
                                     Z_mm=("Z_mm", "first"), n_endpoints=("ObjectId", "size"),
                                     ObjectIds=("ObjectId", lambda x: ";".join(map(str, x))),
                                     Endpoints=("Endpoint", lambda x: ";".join(map(str, x))),
                                     stiffness_values=("Stiffness_N_per_m", lambda x: ";".join(f"{v:g}" for v in sorted(set(x)))),
                                     n_stiffness_values=("Stiffness_N_per_m", "nunique"),
                                     cranial_end=("CranialEnd", lambda x: ";".join(sorted(set(map(str, x))))),
                                     scope_sets=("ScopeIDs", "nunique"))
           .reset_index())
    loc = loc.sort_values(["Vertebra", "Z_mm"], ascending=[True, False]).reset_index(drop=True)
    loc["LocationID"] = [f"{lv}-{i + 1:02d}" for lv, i in zip(loc.Vertebra, loc.groupby("Vertebra").cumcount())]
    iv = iv.merge(loc[["LocExact", "LocationID"]], on="LocExact")
    counts["intervertebral_endpoints"] = len(iv)
    counts["unique_locations_exact"] = int(loc.LocationID.nunique())
    counts["unique_locations_by_level"] = loc.groupby("Vertebra").size().to_dict()
    counts["unique_locations_with_tolerance"] = {f"{t} mm": int(iv[f"Loc_{t}mm"].nunique()) for t in CHECK_TOLS_MM}
    counts["locations_shared_by_different_stiffness_groups"] = int((loc.n_stiffness_values > 1).sum())
    counts["locations_with_both_cranial_and_caudal_roles"] = int(loc.cranial_end.str.contains(";").sum())
    # distinct connections (unordered pairs of locations)
    conn = iv.pivot_table(index="ObjectId", columns="Endpoint", values="LocationID", aggfunc="first").dropna()
    conn["pair"] = conn.apply(lambda r: "|".join(sorted([r[1], r[2]])), axis=1)
    cstat = conn.merge(s[["ObjectId", "Stiffness_N_per_m"]], left_index=True, right_on="ObjectId").groupby("pair").agg(
        n_springs=("ObjectId", "size"), ObjectIds=("ObjectId", lambda x: ";".join(map(str, x))),
        stiffness_values=("Stiffness_N_per_m", lambda x: ";".join(f"{v:g}" for v in sorted(set(x))))).reset_index()
    counts["distinct_connections"] = len(cstat)
    counts["connections_with_repeated_springs"] = int((cstat.n_springs > 1).sum())
    iv.to_csv(OUT / "intervertebral_endpoints.csv", index=False, encoding="utf-8")
    cstat.to_csv(OUT / "distinct_connections.csv", index=False)

    # ---- surfaces
    qc, gaps = [], []
    for lv in LEVELS:
        xyz, qt, lt, info = reconstruct(lv)
        comps = components(xyz, qt)
        outer = comps[0]
        inner_inside = None
        if len(comps) > 1:
            inner_inside = float(winding_number(comps[1].vertices[:5], outer.vertices, outer.faces).mean())
        outer.export(OUT / f"{lv}_outer_recon.stl")
        from scipy.spatial import cKDTree
        stl = KIT / "reference" / f"{lv}_outer.stl"          # earlier staging surface, optional
        staging = trimesh.load(stl, process=True) if stl.exists() else None
        if staging is not None:
            d1 = cKDTree(staging.vertices).query(outer.vertices)[0]
            d2 = cKDTree(outer.vertices).query(staging.vertices)[0]
        lin_comps = components(xyz, lt)
        q = {"vertebra": lv, **info, "boundary_components": len(comps),
             "component_volumes_mm3": [float(c.volume) for c in comps],
             "inner_component_winding_number_wrt_outer": inner_inside,
             "outer": mesh_qc(outer), "outer_linear_corner_only": mesh_qc(lin_comps[0]),
             "vs_staging_outer": ({"staging_vertices": len(staging.vertices), "staging_triangles": len(staging.faces),
                                   "hausdorff_vertices_mm": float(max(d1.max(), d2.max()))} if staging is not None else None),
             "staging_outer_sha256": sha256(stl) if staging is not None else None}
        qc.append(q)
        # surface gap of the unique endpoint locations of this vertebra
        sel = loc[loc.Vertebra == lv]
        pts = sel[["X_mm", "Y_mm", "Z_mm"]].to_numpy(float)
        tri = outer.vertices[outer.faces]
        dist, cp = point_triangle_distance(pts, tri)
        nv = cKDTree(outer.vertices).query(pts)[0]
        wn = winding_number(pts, outer.vertices, outer.faces)
        tri_lin = lin_comps[0].vertices[lin_comps[0].faces]
        dist_lin, _ = point_triangle_distance(pts, tri_lin)
        _, d_tm, _ = trimesh.proximity.closest_point_naive(outer, pts)
        # distance to the other lumbar surfaces (assignment check)
        for i, (_, r) in enumerate(sel.iterrows()):
            gaps.append({"LocationID": r.LocationID, "Vertebra": lv, "X_mm": pts[i, 0], "Y_mm": pts[i, 1], "Z_mm": pts[i, 2],
                         "surface_distance_mm": float(dist[i]), "surface_distance_trimesh_mm": float(d_tm[i]),
                         "nearest_vertex_mm": float(nv[i]), "surface_distance_linear_surface_mm": float(dist_lin[i]),
                         "inside_outer_surface": bool(wn[i] > 0.5), "winding_number": float(wn[i]),
                         "closest_X_mm": cp[i, 0], "closest_Y_mm": cp[i, 1], "closest_Z_mm": cp[i, 2]})
        print(lv, "done", flush=True)
    gaps = pd.DataFrame(gaps)
    # nearest other vertebra surface for each location
    outers = {lv: trimesh.load(OUT / f"{lv}_outer_recon.stl", process=False) for lv in LEVELS}
    other = []
    for _, r in gaps.iterrows():
        p = np.array([[r.X_mm, r.Y_mm, r.Z_mm]])
        dd = {lv: float(point_triangle_distance(p, outers[lv].vertices[outers[lv].faces])[0][0]) for lv in LEVELS}
        best = min(dd, key=dd.get)
        other.append({"nearest_surface_level": best, "nearest_other_level_distance_mm": min(v for k, v in dd.items() if k != r.Vertebra)})
    gaps = pd.concat([gaps, pd.DataFrame(other)], axis=1)
    gaps.to_csv(OUT / "surface_gaps.csv", index=False)
    loc = loc.merge(gaps[["LocationID", "surface_distance_mm", "nearest_vertex_mm", "inside_outer_surface",
                          "closest_X_mm", "closest_Y_mm", "closest_Z_mm", "nearest_surface_level"]], on="LocationID")
    loc.drop(columns=["LocExact"]).to_csv(OUT / "unique_endpoint_locations.csv", index=False)
    g = gaps.surface_distance_mm
    counts["surface_gap_mm"] = {"n": int(len(g)), "mean": float(g.mean()), "median": float(g.median()), "sd": float(g.std(ddof=1)),
                                "min": float(g.min()), "max": float(g.max()),
                                "max_abs_diff_vs_trimesh": float((gaps.surface_distance_mm - gaps.surface_distance_trimesh_mm).abs().max()),
                                "inside_outer_surface": int(gaps.inside_outer_surface.sum()),
                                "nearest_vertex_mean": float(gaps.nearest_vertex_mm.mean()),
                                "linear_surface_mean": float(gaps.surface_distance_linear_surface_mm.mean()),
                                "locations_nearest_to_another_level": int((gaps.nearest_surface_level != gaps.Vertebra).sum())}
    # body-to-level mapping check: endpoint z order and nearest surface
    zc = iv.groupby("Vertebra").Z_mm.mean()
    counts["body_mapping_check"] = {"mean_endpoint_z_by_level": zc.round(2).to_dict(),
                                    "z_decreases_L1_to_L5": bool(all(zc[LEVELS[i]] > zc[LEVELS[i + 1]] for i in range(4))),
                                    "mesh_centroid_z": {q["vertebra"]: float(np.mean(q["outer"]["bounds_mm"], axis=0)[2]) for q in qc}}
    write_json(OUT / "mesh_qc.json", qc)
    write_json(OUT / "counts.json", counts)
    print({k: v for k, v in counts.items() if k != "category_vs_staging_flag_disagreements"})


if __name__ == "__main__":
    main()
