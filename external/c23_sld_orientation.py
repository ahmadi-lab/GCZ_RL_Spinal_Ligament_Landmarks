"""C23 - Orientation diagnosis of the released SLD for every vertebra of both datasets (no annotation is read).

SpineLib takes the left-right axis of a vertebra from a symmetry plane (SymmetryPlane.fit_symmetry_plane): the initial plane normal
is the principal axis of the preprocessed surface closest to the right-left direction, refined by one point-to-plane ICP iteration
between the surface and its mirror image. For each vertebra this script records, on the surface exactly as SLD preprocesses it
(LPS -> RAS, pyACVD remeshing, smoothing, hole filling, cleaning): the eigenvalues of the principal axes and their ratios, the angle
between the initial normal and the right-left axis, the angle of the fitted symmetry normal, and, from the surface itself, the axial
rotation of the anterior direction (body centroid minus posterior-elements centroid) and the left-right mirror asymmetry (median
distance between the surface mirrored at its sagittal centroid plane and the surface). Output: outputs/c23_sld_orientation/
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, out_dir, write_json
from c18_sld_diagnose import experimental_meshes_merged

sys.path.insert(0, str(BASE / "code" / "ligament"))
import sld_official as so  # noqa: E402
from data_io import RAW_ROOT, read_vtk_polydata  # noqa: E402

O = out_dir("c23_sld_orientation")
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
CODE = {"Verse005": "S01", "Verse561": "S02", "Verse581": "S03"}


def analyse(name, lv, verts, faces):
    SpineLib, conv, _ = so._load_spinelib(True)
    from vtk.util.numpy_support import vtk_to_numpy
    g = conv.polydata_remesh(so._polydata(verts * so.LPS_TO_RAS, faces), subdivide=3, clusters=5000)
    g = conv.polydata_clean(conv.polydata_fillHoles(conv.polydata_smooth(g, iterations=10), maximumHoleSize=1000.0))
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    ev, eva = conv.pca_eigenvectors(P)
    ev, eva = np.asarray(ev), np.asarray(eva)
    order = np.argsort(eva)[::-1]
    lam = eva[order]
    k = int(np.argmax(np.abs(ev @ [1.0, 0.0, 0.0])))
    init = float(np.degrees(np.arccos(min(1.0, abs(ev[k] @ [1.0, 0.0, 0.0])))))
    plane = SpineLib.SymmetryPlane.fit_symmetry_plane(geometry=g, numIterations=1)
    fit = float(np.degrees(np.arccos(min(1.0, abs(np.array(plane.GetNormal()) @ [1.0, 0.0, 0.0])))))
    R = verts * so.LPS_TO_RAS
    y = R[:, 1]
    ap = R[y > np.percentile(y, 70)].mean(0) - R[y < np.percentile(y, 10)].mean(0)
    rot = float(np.degrees(np.arctan2(ap[0], ap[1])))
    M = R.copy()
    M[:, 0] = 2 * R[:, 0].mean() - M[:, 0]
    asym = float(np.median(cKDTree(R).query(M)[0]))
    return {"dataset": name, "vertebra": lv, "eig1": lam[0], "eig2": lam[1], "eig3": lam[2], "ratio_2_to_1": lam[1] / lam[0],
            "ratio_3_to_2": lam[2] / lam[1], "initial_normal_angle_to_R_deg": init, "fitted_symmetry_normal_angle_to_R_deg": fit,
            "surface_axial_rotation_deg": rot, "mirror_asymmetry_median_mm": asym}


def main():
    rows = []
    for lv, (v, f) in experimental_meshes_merged().items():
        rows.append(analyse("Experimental", lv, v, f))
    for s, levels in COHORT.items():
        for lv in levels:
            v, f = read_vtk_polydata(RAW_ROOT / s / f"{s}_{lv}.vtk")
            rows.append(analyse("Expert-Annotated", f"{CODE[s]} {lv}", v, f))
    df = pd.DataFrame(rows)
    df.to_csv(O / "orientation_diagnosis.csv", index=False)
    e5 = df[(df.dataset == "Experimental") & (df.vertebra == "L5")].iloc[0]
    others = df[~((df.dataset == "Experimental") & (df.vertebra == "L5"))]
    write_json(O / "summary.json", {"experimental_L5": e5.to_dict(), "others_max_ratio_2_to_1": float(others.ratio_2_to_1.max()),
                                    "others_max_initial_angle_deg": float(others.initial_normal_angle_to_R_deg.max()),
                                    "others_max_fitted_angle_deg": float(others.fitted_symmetry_normal_angle_to_R_deg.max()),
                                    "experimental_axial_rotation_range_deg": [float(df[df.dataset == "Experimental"].surface_axial_rotation_deg.min()),
                                                                              float(df[df.dataset == "Experimental"].surface_axial_rotation_deg.max())],
                                    "experimental_asymmetry_range_mm": [float(df[df.dataset == "Experimental"].mirror_asymmetry_median_mm.min()),
                                                                        float(df[df.dataset == "Experimental"].mirror_asymmetry_median_mm.max())],
                                    "reference_files_opened": False})
    pd.set_option("display.width", 220)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
