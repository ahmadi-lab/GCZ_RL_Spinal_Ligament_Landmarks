"""C24 - Distance of every SLD landmark of the 3D Slicer run to the input surface of its vertebra (Experimental Dataset).

Reads external/outputs/c19_sld_slicer/Experimental_<variant>_landmarks.csv (LPS) and the five outer surfaces as read by 3D Slicer
(vertex merging, c18_sld_diagnose.experimental_meshes_merged), and records the largest point-to-triangle distance with a VTK cell
locator. No annotation is read. Output: outputs/c24_sld_on_surface/summary.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from common import OUT, out_dir, write_json
from c18_sld_diagnose import experimental_meshes_merged

O = out_dir("c24_sld_on_surface")


def locator(v, f):
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(v, dtype=float), deep=True))
    cells = vtk.vtkCellArray()
    for t in f:
        cells.InsertNextCell(3, [int(x) for x in t])
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    loc = vtk.vtkCellLocator()
    loc.SetDataSet(poly)
    loc.BuildLocator()
    return loc


def read(path):
    d = pd.read_csv(path)
    for c in "xyz":   # files written before the writer fix hold "np.float64(...)" text
        d[c] = d[c].astype(str).str.replace(r"np\.float64\((.*)\)", r"\1", regex=True).astype(float)
    return d


def main():
    M = experimental_meshes_merged()
    L = {lv: locator(*M[lv]) for lv in M}
    res = {}
    for var in ("released", "routine_isolation", "vertebra_isolation"):
        d = read(OUT / "c19_sld_slicer" / f"Experimental_{var}_landmarks.csv")
        dist = []
        for _, r in d.iterrows():
            cp, cid, sid, d2 = [0.0, 0.0, 0.0], vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
            L[r.level].FindClosestPoint([r.x, r.y, r.z], cp, cid, sid, d2)
            dist.append(float(d2) ** 0.5)
        res[var] = {"landmarks": int(len(d)), "max_distance_to_input_surface_mm": float(max(dist)),
                    "per_level_class": d.groupby(["level", "key"]).size().rename("n").reset_index().to_dict("records")}
        print(var, len(d), f"{max(dist):.2e} mm")
    write_json(O / "summary.json", res)


if __name__ == "__main__":
    main()
