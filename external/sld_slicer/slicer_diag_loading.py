"""Compare a model loaded through Slicer's model reader with the same STL read by vtkSTLReader (run inside Slicer)."""
import json
import os

import numpy as np
import slicer
import vtk
from vtk.util.numpy_support import vtk_to_numpy

OUT = os.environ["GCZRL_SLD_OUT"]
A = os.environ.get("GCZRL_A01", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "a01_audit"))
res = {}
for lv in ["L5", "L3"]:
    path = os.path.join(A, f"{lv}_outer_recon.stl")
    n = slicer.util.loadNodeFromFile(path, "ModelFile", {"coordinateSystem": "LPS"})
    p = n.GetPolyData()
    r = vtk.vtkSTLReader()
    r.SetFileName(path)
    r.Update()
    q = r.GetOutput()
    P, Q = vtk_to_numpy(p.GetPoints().GetData()), vtk_to_numpy(q.GetPoints().GetData())
    res[lv] = {"node_points": int(p.GetNumberOfPoints()), "reader_points": int(q.GetNumberOfPoints()),
               "node_cells": int(p.GetNumberOfCells()), "reader_cells": int(q.GetNumberOfCells()),
               "node_polys": int(p.GetNumberOfPolys()), "node_strips": int(p.GetNumberOfStrips()),
               "node_point_arrays": [p.GetPointData().GetArrayName(i) for i in range(p.GetPointData().GetNumberOfArrays())],
               "node_cell_arrays": [p.GetCellData().GetArrayName(i) for i in range(p.GetCellData().GetNumberOfArrays())],
               "node_dtype": str(P.dtype), "reader_dtype": str(Q.dtype),
               "node_bounds": [round(b, 3) for b in p.GetBounds()], "reader_bounds": [round(b, 3) for b in q.GetBounds()],
               "node_has_parent_transform": n.GetParentTransformNode() is not None,
               "storage_coordinate_system": n.GetStorageNode().GetCoordinateSystem() if n.GetStorageNode() else None}
with open(os.path.join(OUT, "loading_comparison.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
slicer.app.exit(0)
