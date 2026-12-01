"""Released SLD (SpineToolkit, commit 62f39cf) executed inside 3D Slicer with the real SlicerVMTK centerline extraction.

Run:  Slicer.exe --no-main-window --no-splash --python-script sld_slicer_run.py
Environment: GCZRL_SPINETOOLKIT (SpineToolkit checkout), GCZRL_SLD_JOBS (JSON list of jobs), GCZRL_SLD_OUT (output folder).

Each job loads the vertebra surfaces of one spine as Slicer model nodes (coordinate system LPS, converted by Slicer to RAS as for
any loaded model; STL files are read with vertex merging by Slicer's reader) and runs the steps of LigamentDetectionLogic.run
unchanged: pyACVD remeshing (subdivide 3, 5000 clusters), 10 smoothing iterations, hole filling (1000), cleaning;
SpineLib.Spine(max_angle=60); shape decomposition per vertebra (with_lamina=False; a failing vertebra is skipped, as in the
module); LigamentLandmarks; every landmark snapped to the closest point of the loaded model. The module class itself is also
called once per job; at this commit it does not run with its own SpineLib (Spine() has no model_nodes/calculate_orientation
arguments and Vertebra no modelNode), and the error is recorded.

Variants (identical up to the ligament routines):
  released            SpineLib.LigamentLandmarks as released: the six routines in one try block (an error ends all later work)
  routine_isolation   the six released routines in the released order, each in its own try block (as external/c07_sld_steps.py)
  vertebra_isolation  each released routine applied to one vertebra (CL: one joint) at a time, in the released order, each call in
                      its own try block, so that a failure on one vertebra does not cancel the others; LF reads the CL landmarks
                      as released. No routine, parameter, or geometry is changed.
Outputs per job: <job>_<variant>_landmarks.csv (LPS, mm), <job>_record.json, <job>_stdout.txt
"""
import contextlib
import io
import json
import os
import sys
import time
import traceback

import numpy as np
import slicer
import vtk
from vtk.util.numpy_support import vtk_to_numpy

ROOT = os.environ["GCZRL_SPINETOOLKIT"]
OUT = os.environ["GCZRL_SLD_OUT"]
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("matplotlibback", "Agg")        # plotting backend only (SpineLib draws diagnostic plots); no GUI windows in batch
import matplotlib  # noqa: E402
matplotlib.use("Agg")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "LigamentLandmarkDetection"))
# Environment compatibility (no effect on any computation): vtk_convenience.py imports vtkIdFilter, which VTK 9.6 (Slicer 5.12)
# no longer provides (renamed vtkGenerateIds). The name is imported but never used, so an alias lets the released file load.
if not hasattr(vtk, "vtkIdFilter"):
    class _vtkIdFilterNotUsed:
        pass
    vtk.vtkIdFilter = _vtkIdFilterNotUsed
    import vtkmodules.vtkFiltersCore as _fc
    _fc.vtkIdFilter = _vtkIdFilterNotUsed
COMPAT = {"vtkIdFilter_alias": not hasattr(vtk, "vtkGenerateIds") is False}
import SpineLib  # noqa: E402  (as released: validates requirements and the SlicerIGT/SlicerVMTK extensions)
import vtk_convenience as conv  # noqa: E402

LIB_IDS = ["L5", "L4", "L3", "L2", "L1", "T13", "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
           "C7", "C6", "C5", "C4", "C3", "C2", "C1"]
STEPS = [("ALL_PLL", 7), ("CL", 4), ("ISL", 7), ("LF", 3), ("ITL", 1), ("SSL", 1)]   # LigamentLandmarks.__init__
RAS_TO_LPS = np.array([-1.0, -1.0, 1.0])


class PBM:                                   # progress bar without a window (only updateProgress is used by SpineLib)
    def createProgressBar(self, parent=None, maximum=100):
        pass

    def updateProgress(self, text=None):
        pass

    def closeProgressBar(self):
        pass


class SubSpine:                              # a released routine iterates spine.vertebrae only
    def __init__(self, vertebrae):
        self.vertebrae = vertebrae


def file_points(path):
    """Points as stored in the file (no coordinate conversion), for the LPS -> RAS check."""
    if path.lower().endswith(".stl"):
        r = vtk.vtkSTLReader()
    else:
        r = vtk.vtkPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return vtk_to_numpy(r.GetOutput().GetPoints().GetData()).astype(float)


def load_models(job):
    """Load every surface as a model node in LPS. The models reader takes the coordinate system as the integer constant of
    vtkMRMLStorageNode (a string value is silently read as RAS); every node is checked: its points must equal the file points
    with x and y negated (LPS -> RAS)."""
    slicer.mrmlScene.Clear(0)
    nodes = {}
    for lv, path in job["files"].items():
        n = slicer.util.loadNodeFromFile(path, "ModelFile", {"coordinateSystem": slicer.vtkMRMLStorageNode.CoordinateSystemLPS})
        n.SetName(f"{job['name']}_{lv}")
        got = vtk_to_numpy(n.GetPolyData().GetPoints().GetData()).astype(float)
        ref = file_points(path)
        if got.shape != ref.shape or not np.allclose(got, ref * RAS_TO_LPS, atol=1e-4):
            raise RuntimeError(f"{path}: model not converted from LPS to RAS as expected")
        nodes[lv] = n
    return nodes


def preprocess(pd_):
    g = conv.polydata_remesh(pd_, subdivide=3, clusters=5000)
    g = conv.polydata_smooth(g, iterations=10)
    g = conv.polydata_fillHoles(g, maximumHoleSize=1000.0)
    return conv.polydata_clean(g)


def npts(p):
    return 0 if p is None or p.GetPoints() is None else int(p.GetNumberOfPoints())


def run_variant(job, variant, rec):
    nodes = load_models(job)
    levels = sorted(nodes, key=LIB_IDS.index)                 # inferior to superior, as the module orders its nodes
    info = {"variant": variant, "mesh_points_loaded": {lv: int(nodes[lv].GetPolyData().GetNumberOfPoints()) for lv in levels}}
    t0 = time.time()
    geoms = [preprocess(nodes[lv].GetPolyData()) for lv in levels]
    pbm = PBM()
    spine = SpineLib.Spine(geometries=geoms, indices=[LIB_IDS.index(lv) for lv in levels], max_angle=60.0)
    info["decomposition_errors"] = {}
    for vt in spine.vertebrae:
        try:
            vt.get_shape_decomposition(progressBarManager=pbm, with_lamina=False)
        except Exception as e:  # noqa: BLE001  (the module also continues with the next vertebra)
            info["decomposition_errors"][vt.name] = f"{type(e).__name__}: {e}"
    info["orientation"] = {vt.name: {"r": np.round(vt.orientation.r, 4).tolist(), "a": np.round(vt.orientation.a, 4).tolist(),
                                     "s": np.round(vt.orientation.s, 4).tolist()} for vt in spine.vertebrae}
    info["regions"] = {}
    info["centerline_lengths_mm"] = {}
    for vt in spine.vertebrae:
        sd = getattr(vt, "shapeDecomposition", None)
        if sd is None:
            continue
        info["regions"][vt.name] = {k: npts(p) for k, p in sd.process_polydata.items()}
        cl = {}
        for k, c in getattr(sd, "centerlines", {}).items():
            try:
                pts = np.array(c.GetCurvePointsWorld().GetData())
                cl[k] = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
            except Exception:  # noqa: BLE001
                cl[k] = None
        info["centerline_lengths_mm"][vt.name] = cl
    status = {}
    if variant == "released":
        res = SpineLib.LigamentLandmarks(spine, progressBarManager=pbm)
        status["LigamentLandmarks"] = "returned"
    else:
        LL = SpineLib.LigamentLandmarks.__new__(SpineLib.LigamentLandmarks)
        LL.progressBarManager = pbm
        for name, num in STEPS:
            fn = getattr(LL, f"_detect_{name}")
            if variant == "routine_isolation":
                units = [("all", spine)]
            elif name == "CL":
                units = [(f"{a.name}-{b.name}", SubSpine([a, b])) for a, b in zip(spine.vertebrae, spine.vertebrae[1:])]
            else:
                units = [(vt.name, SubSpine([vt])) for vt in spine.vertebrae]
            for uname, sub in units:
                try:
                    fn(sub, num, pbm)
                    status[f"{name}:{uname}"] = "ok"
                except Exception as e:  # noqa: BLE001
                    status[f"{name}:{uname}"] = f"{type(e).__name__}: {e}"
    info["routine_status"] = status
    rows = []
    for vt, lv in zip(spine.vertebrae, levels):
        for key, pts in (vt.ligament_landmarks or {}).items():
            try:
                arr = np.asarray(pts, float).reshape(-1, 3)
                snapped = np.asarray(conv.find_closest_points(nodes[lv].GetPolyData(), arr), float).reshape(-1, 3)
            except Exception as e:  # noqa: BLE001
                info.setdefault("snap_errors", []).append(f"{lv} {key}: {type(e).__name__}: {e}")
                continue
            for i, p in enumerate(snapped * RAS_TO_LPS):
                rows.append(f"{job['name']},{variant},{lv},{key},{i},{float(p[0])!r},{float(p[1])!r},{float(p[2])!r}")
    with open(os.path.join(OUT, f"{job['name']}_{variant}_landmarks.csv"), "w", encoding="utf-8") as fh:
        fh.write("dataset,variant,level,key,point_index,x,y,z\n" + "\n".join(rows) + ("\n" if rows else ""))
    info["landmark_points"] = len(rows)
    info["seconds"] = round(time.time() - t0, 1)
    rec["variants"][variant] = info


def module_check(job, rec):
    """Call the released module class once (its logic.run) and record the outcome."""
    load_models(job)
    try:
        import LigamentDetection
        LigamentDetection.LigamentDetectionLogic().run(progressBarManager=PBM())
        rec["module_logic_run"] = "completed"
    except Exception as e:  # noqa: BLE001
        rec["module_logic_run"] = f"{type(e).__name__}: {e}"


jobs = json.load(open(os.environ["GCZRL_SLD_JOBS"], encoding="utf-8"))
summary = {"slicer_version": slicer.app.applicationVersion, "slicer_revision": slicer.app.revision, "python": sys.version,
           "extensions": list(slicer.app.extensionsManagerModel().installedExtensions), "jobs": []}
try:
    import importlib.metadata as md
    summary["packages"] = {p: md.version(p) for p in ("open3d", "pyacvd", "pyvista", "scikit-spatial", "scikit-learn", "numpy", "scipy")}
except Exception:  # noqa: BLE001
    pass
summary["extract_centerline_module"] = str(getattr(slicer.modules, "extractcenterline", None))
for job in jobs:
    rec = {"job": job["name"], "variants": {}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        module_check(job, rec)
        for variant in job.get("variants", ["released", "routine_isolation", "vertebra_isolation"]):
            try:
                run_variant(job, variant, rec)
            except Exception as e:  # noqa: BLE001
                rec["variants"][variant] = {"fatal": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
    with open(os.path.join(OUT, f"{job['name']}_stdout.txt"), "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    with open(os.path.join(OUT, f"{job['name']}_record.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    summary["jobs"].append(job["name"])
    with open(os.path.join(OUT, "slicer_run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
slicer.app.exit(0)
