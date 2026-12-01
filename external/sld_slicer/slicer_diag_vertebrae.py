"""Per-vertebra diagnosis of SpineLib.Spine construction inside 3D Slicer (run with Slicer --python-script).

Builds the Spine of the Experimental Dataset vertebra by vertebra (as Spine.__init__ does: spine orientation from all
geometries, then one Vertebra per geometry) so that a failing vertebra is identified, for two readings of the same STL files:
merged (Slicer's model reader, vertex merging on) and unmerged (vtkSTLReader with merging off: one vertex per triangle corner,
as the standalone harness read them). Records the remeshed size, the symmetry-plane normal, the orientation, and the error.
Output: GCZRL_SLD_OUT/vertebra_construction.json"""
import json
import os
import sys
import traceback

import numpy as np
import slicer
import vtk

ROOT = os.environ["GCZRL_SPINETOOLKIT"]
OUT = os.environ["GCZRL_SLD_OUT"]
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("matplotlibback", "Agg")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
sys.path.insert(0, ROOT)
if not hasattr(vtk, "vtkIdFilter"):
    class _NotUsed:
        pass
    vtk.vtkIdFilter = _NotUsed
    import vtkmodules.vtkFiltersCore as _fc
    _fc.vtkIdFilter = _NotUsed
import SpineLib  # noqa: E402
import vtk_convenience as conv  # noqa: E402

A = os.environ.get("GCZRL_A01", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "a01_audit"))
LIB = ["L5", "L4", "L3", "L2", "L1"]


def read(path, merge):
    r = vtk.vtkSTLReader()
    r.SetFileName(path)
    r.SetMerging(1 if merge else 0)
    r.Update()
    pd_ = vtk.vtkPolyData()
    pd_.DeepCopy(r.GetOutput())
    pts = pd_.GetPoints()
    for i in range(pts.GetNumberOfPoints()):          # LPS -> RAS, as Slicer does on loading an LPS model
        x, y, z = pts.GetPoint(i)
        pts.SetPoint(i, -x, -y, z)
    pts.Modified()
    return pd_


def prep(p):
    g = conv.polydata_remesh(p, subdivide=3, clusters=5000)
    g = conv.polydata_smooth(g, iterations=10)
    g = conv.polydata_fillHoles(g, maximumHoleSize=1000.0)
    return conv.polydata_clean(g)


res = {}
for merge in (True, False):
    key = "merged" if merge else "unmerged"
    geoms = [prep(read(os.path.join(A, f"{lv}_outer_recon.stl"), merge)) for lv in LIB]
    info = {"remeshed_points": [int(g.GetNumberOfPoints()) for g in geoms]}
    try:
        so = SpineLib.Spine.init_spine_orientation(None, geoms)
        info["spine_orientation"] = {"r": np.round(so.r, 4).tolist(), "a": np.round(so.a, 4).tolist(), "s": np.round(so.s, 4).tolist()}
    except Exception as e:  # noqa: BLE001
        info["spine_orientation_error"] = f"{type(e).__name__}: {e}"
        so = None
    info["vertebrae"] = {}
    for i, (lv, g) in enumerate(zip(LIB, geoms)):
        rec = {}
        try:
            plane = SpineLib.SymmetryPlane.fit_symmetry_plane(geometry=g, numIterations=1)
            n = np.array(plane.GetNormal())
            rec["symmetry_normal_angle_to_R_deg"] = float(np.degrees(np.arccos(min(1.0, abs(n @ [1, 0, 0])))))
        except Exception as e:  # noqa: BLE001
            rec["symmetry_error"] = f"{type(e).__name__}: {e}"
        try:
            v = SpineLib.Vertebra(spineGeometries=geoms, geometry=g, index=LIB.index(lv), spineOrientation=so, max_angle=60.0)
            rec["orientation"] = {"r": np.round(v.orientation.r, 4).tolist(), "a": np.round(v.orientation.a, 4).tolist()}
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-1200:]
        info["vertebrae"][lv] = rec
    res[key] = info
    with open(os.path.join(OUT, "vertebra_construction.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
slicer.app.exit(0)
