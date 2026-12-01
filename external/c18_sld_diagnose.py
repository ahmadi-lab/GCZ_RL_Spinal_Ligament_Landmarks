"""C18 - Diagnosis of the released SLD routines that fail on the Experimental Dataset (CL, ISL; LF depends on CL).

Runs the released SpineLib pipeline (preprocessing, Spine, shape decomposition) exactly as c07_sld_steps.py and
code/ligament/sld_official.py do, then records every intermediate quantity that CL and ISL use, for the five
Experimental vertebrae and, as a control on which every routine succeeds, the five lumbar vertebrae of Verse581:

  * mesh input: vertices, faces, components, watertightness, Euler characteristic, edge lengths, bounds, axis extents
  * orientation found by SpineLib (r, a, s) against the RAS axes, and the symmetry plane
  * shape decomposition: number of points of every process region; spinous and articular centerline end points
  * CL: for each joint and side, the inferior articular-superior (AS) region of the lower vertebra and the
    articular-inferior (AI) region of the upper vertebra: surface distance between them, and the released contact step
    (get_contact_polydata) with the number of points and cells it keeps
  * ISL: the released steps (remesh, centerline main component, misaligned-face elimination, plane cut) with the size of
    every intermediate result

No reference annotation is read. Nothing in SpineLib is modified. Output: outputs/c18_sld_diagnosis/
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, write_json

sys.path.insert(0, str(BASE / "code" / "ligament"))
import sld_official as so  # noqa: E402
from data_io import RAW_ROOT, read_vtk_polydata  # noqa: E402

O = out_dir("c18_sld_diagnosis")


def experimental_meshes():
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    out = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        out[lv] = (np.asarray(m.vertices, float) @ R0.T + t0, np.asarray(m.faces, np.int64))
    return out


def experimental_meshes_merged():
    """The same STL files read as 3D Slicer reads them: vtkSTLReader with point merging (its default), so that the triangles
    share their vertices and form one connected surface. The frame transform (identity, ANSYS = LPS) is applied unchanged."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    out = {}
    for lv in LEVELS:
        r = vtk.vtkSTLReader()
        r.SetFileName(str(OUT / "a01_audit" / f"{lv}_outer_recon.stl"))
        r.MergingOn()
        r.Update()
        pdata = r.GetOutput()
        v = vtk_to_numpy(pdata.GetPoints().GetData()).astype(float)
        f = vtk_to_numpy(pdata.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
        out[lv] = (v @ R0.T + t0, f)
    return out


def verse_meshes(subj="Verse581"):
    return {lv: read_vtk_polydata(RAW_ROOT / subj / f"{subj}_{lv}.vtk") for lv in LEVELS}


def np_points(pd_):
    from vtk.util.numpy_support import vtk_to_numpy
    if pd_ is None or pd_.GetPoints() is None:
        return np.zeros((0, 3))
    return vtk_to_numpy(pd_.GetPoints().GetData()).astype(float)


def mesh_qc(verts, faces):
    m = trimesh.Trimesh(verts, faces, process=False)
    e = m.edges_unique_length
    ext = verts.max(0) - verts.min(0)
    return {"vertices": int(len(verts)), "faces": int(len(faces)), "components": int(len(m.split(only_watertight=False))),
            "watertight": bool(m.is_watertight), "winding_consistent": bool(m.is_winding_consistent), "euler": int(m.euler_number),
            "volume_mm3": float(m.volume), "edge_median_mm": float(np.median(e)), "extent_x_mm": float(ext[0]),
            "extent_y_mm": float(ext[1]), "extent_z_mm": float(ext[2])}


def run(meshes, dataset):
    SpineLib, conv, EC = so._load_spinelib(True)
    import matplotlib.pyplot as plt
    levels = sorted(meshes, key=so.LIB_IDS.index)
    raw_ras = {lv: so._polydata(meshes[lv][0] * so.LPS_TO_RAS, meshes[lv][1]) for lv in levels}
    geoms = []
    for lv in levels:
        g = conv.polydata_remesh(raw_ras[lv], subdivide=3, clusters=5000)
        g = conv.polydata_smooth(g, iterations=10)
        g = conv.polydata_fillHoles(g, maximumHoleSize=1000.0)
        geoms.append(conv.polydata_clean(g))
    pbm = SpineLib.ProgressBarManager(layout=None)
    rows_v, rows_cl, rows_isl, rows_reg = [], [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        spine = SpineLib.Spine(geometries=geoms, indices=[so.LIB_IDS.index(lv) for lv in levels], max_angle=60.0)
        for vt in spine.vertebrae:
            plt.close("all")
            vt.get_shape_decomposition(progressBarManager=pbm, with_lamina=False)
    for vt, lv in zip(spine.vertebrae, levels):
        o = vt.orientation
        q = mesh_qc(*meshes[lv])
        rows_v.append({"dataset": dataset, "level": lv, **q,
                       "r_dot_R": float(np.dot(o.r, [1, 0, 0])), "a_dot_A": float(np.dot(o.a, [0, 1, 0])), "s_dot_S": float(np.dot(o.s, [0, 0, 1])),
                       "r": np.round(o.r, 3).tolist(), "a": np.round(o.a, 3).tolist(), "s": np.round(o.s, 3).tolist()})
        sd = vt.shapeDecomposition
        for k, p in sd.process_polydata.items():
            pts = np_points(p)
            rows_reg.append({"dataset": dataset, "level": lv, "region": k, "points": len(pts),
                             "centroid": np.round(pts.mean(0), 2).tolist() if len(pts) else None})
        # spinous centerline
        try:
            cps = np.array(sd.centerlines["S"].GetCurvePointsWorld().GetData())
        except Exception as e:  # noqa: BLE001
            cps = np.zeros((0, 3))
        # ISL steps (released code, instrumented)
        rec = {"dataset": dataset, "level": lv, "spinous_points": len(np_points(sd.process_polydata.get("S"))),
               "centerline_points": len(cps), "centerline_length_mm": float(np.linalg.norm(np.diff(cps, axis=0), axis=1).sum()) if len(cps) > 1 else 0.0}
        try:
            sp = conv.polydata_remesh(sd.process_polydata["S"], 2, 5000)
            rec["spinous_remeshed_points"] = len(np_points(sp))
            mc = conv.calc_main_component(list(cps))
            mc = conv.closest_vector([mc], np.average([o.s, o.a], axis=0))
            mc = conv.normalize(mc[0] * mc[1])
            rec["main_comp"] = np.round(mc, 3).tolist()
            rec["main_comp_dot_A"] = float(np.dot(mc, o.a))
            local_r = np.cross(mc, o.s)
            local_s = np.cross(local_r, mc)
            rec["local_r_norm"] = float(np.linalg.norm(local_r))
            sup = conv.eliminate_misaligned_faces(sp, cps.mean(axis=0), local_s, 45.0)
            rec["superior_faces_points"] = len(np_points(sup))
            inter = conv.cut_plane(sup, cps.mean(axis=0), local_r)
            rec["superior_intersection_points"] = len(np_points(inter))
            spp = np_points(sp)
            rec["centerline_mean_to_spinous_min_mm"] = float(cKDTree(spp).query(cps.mean(axis=0))[0]) if len(spp) else None
            d = (spp - cps.mean(axis=0)) @ (local_r / max(np.linalg.norm(local_r), 1e-12))
            rec["spinous_points_left_of_plane"] = int((d < 0).sum())
            rec["spinous_points_right_of_plane"] = int((d > 0).sum())
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        rows_isl.append(rec)
    # CL steps (released code, instrumented)
    for inf, sup in zip(spine.vertebrae, spine.vertebrae[1:]):
        for kAS, kAI, side in (("ASL", "AIL", "left"), ("ASR", "AIR", "right")):
            a = inf.shapeDecomposition.process_polydata.get(kAS)
            b = sup.shapeDecomposition.process_polydata.get(kAI)
            pa, pb = np_points(a), np_points(b)
            rec = {"dataset": dataset, "joint": f"{inf.name}-{sup.name}", "side": side, "inf_AS_points": len(pa), "sup_AI_points": len(pb)}
            if len(pa) and len(pb):
                da = cKDTree(pb).query(pa)[0]
                rec.update({"AS_to_AI_min_mm": float(da.min()), "AS_to_AI_median_mm": float(np.median(da)),
                            "AS_within_2mm_pct": float((da <= 2).mean() * 100), "AS_within_4mm_pct": float((da <= 4).mean() * 100),
                            "centroid_distance_mm": float(np.linalg.norm(pa.mean(0) - pb.mean(0)))})
                for name, p1, p2 in (("inf_contact", b, a), ("sup_contact", a, b)):
                    try:
                        c = conv.get_contact_polydata(p1, p2)
                        rec[f"{name}_points"] = len(np_points(c))
                        rec[f"{name}_cells"] = int(c.GetNumberOfCells()) if c is not None else 0
                    except Exception as e:  # noqa: BLE001
                        rec[f"{name}_error"] = f"{type(e).__name__}: {e}"
            rows_cl.append(rec)
    return rows_v, rows_reg, rows_isl, rows_cl


def main():
    t0 = time.time()
    allv, allr, alli, allc = [], [], [], []
    for name, meshes in (("Experimental, STL as loaded by c01/c07 (no vertex merging)", experimental_meshes()),
                         ("Experimental, STL read with vertex merging (as 3D Slicer)", experimental_meshes_merged()),
                         ("Verse581 (control)", verse_meshes())):
        v, r, i, c = run(meshes, name)
        allv += v
        allr += r
        alli += i
        allc += c
        print(f"{name} done ({round(time.time() - t0)} s)", flush=True)
    for nm, rows in (("vertebrae.csv", allv), ("regions.csv", allr), ("isl_steps.csv", alli), ("cl_steps.csv", allc)):
        pd.DataFrame(rows).to_csv(O / nm, index=False)
    write_json(O / "run_record.json", {"seconds": round(time.time() - t0), "reference_files_opened": False,
                                       "spinelib": "unmodified (scripts/spinelib_files.csv)", "centerline": "cross-section medial stub"})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(allc).round(2).to_string())
    print(pd.DataFrame(alli).drop(columns=["main_comp"], errors="ignore").round(2).to_string())


if __name__ == "__main__":
    main()
