"""C20 - Released SLD outside 3D Slicer (code/ligament/sld_official.py: unmodified SpineLib, Slicer stub, VMTK centerline
replaced by a cross-section medial approximation), with the same three variants as the 3D Slicer run
(external/sld_slicer/sld_slicer_run.py):

  released            SpineLib.LigamentLandmarks as released (six routines in one try block)
  routine_isolation   each released routine in its own try block (= external/c07_sld_steps.py)
  vertebra_isolation  each released routine applied to one vertebra (CL: one joint) at a time, each call in its own try block

Preprocessing, coordinate conversion (LPS -> RAS for SpineLib, back to LPS), and snapping as in sld_official.py; the Experimental
STL files are read with vertex merging (vtkSTLReader default, as 3D Slicer reads them), which leaves the remeshed input of SpineLib
unchanged (c18). Output format identical to the Slicer run: outputs/c20_sld_standalone/<dataset>_<variant>_landmarks.csv (LPS, mm)
and <dataset>_record.json. No reference annotation is read.
  python c20_sld_standalone_variants.py --experimental
  python c20_sld_standalone_variants.py --verse Verse005 Verse561 Verse581
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time

import numpy as np

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, write_json
from c18_sld_diagnose import experimental_meshes_merged

sys.path.insert(0, str(BASE / "code" / "ligament"))
import sld_official as so  # noqa: E402
from data_io import RAW_ROOT, read_vtk_polydata  # noqa: E402

O = out_dir("c20_sld_standalone")
STEPS = [("ALL_PLL", 7), ("CL", 4), ("ISL", 7), ("LF", 3), ("ITL", 1), ("SSL", 1)]
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}


class SubSpine:
    def __init__(self, vertebrae):
        self.vertebrae = vertebrae


def run(meshes, variant):
    SpineLib, conv, _ = so._load_spinelib(True)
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
    status, derr = {}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        spine = SpineLib.Spine(geometries=geoms, indices=[so.LIB_IDS.index(lv) for lv in levels], max_angle=60.0)
        for vt in spine.vertebrae:
            try:
                plt.close("all")
                vt.get_shape_decomposition(progressBarManager=pbm, with_lamina=False)
            except Exception as e:  # noqa: BLE001
                derr[vt.name] = f"{type(e).__name__}: {e}"
        if variant == "released":
            SpineLib.LigamentLandmarks(spine, progressBarManager=pbm)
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
                        plt.close("all")
                        fn(sub, num, pbm)
                        status[f"{name}:{uname}"] = "ok"
                    except Exception as e:  # noqa: BLE001
                        status[f"{name}:{uname}"] = f"{type(e).__name__}: {e}"
    rows = []
    for vt, lv in zip(spine.vertebrae, levels):
        for key, pts in (vt.ligament_landmarks or {}).items():
            arr = so._as_points(pts)
            if arr is None:
                continue
            snapped = np.asarray(conv.find_closest_points(raw_ras[lv], arr), float).reshape(-1, 3) * so.LPS_TO_RAS
            rows += [(lv, key, i, *p) for i, p in enumerate(snapped)]
    return rows, {"routine_status": status, "decomposition_errors": derr,
                  "orientation": {vt.name: {"r": np.round(vt.orientation.r, 4).tolist(), "a": np.round(vt.orientation.a, 4).tolist()}
                                  for vt in spine.vertebrae}}


def job(name, meshes):
    rec = {"job": name, "variants": {}}
    for variant in ("released", "routine_isolation", "vertebra_isolation"):
        t0 = time.time()
        rows, info = run(meshes, variant)
        with open(O / f"{name}_{variant}_landmarks.csv", "w", encoding="utf-8") as fh:
            fh.write("dataset,variant,level,key,point_index,x,y,z\n")
            fh.writelines(f"{name},{variant},{lv},{k},{i},{float(x)!r},{float(y)!r},{float(z)!r}\n" for lv, k, i, x, y, z in rows)
        rec["variants"][variant] = {**info, "landmark_points": len(rows), "seconds": round(time.time() - t0, 1)}
        print(f"{name} {variant}: {len(rows)} points ({rec['variants'][variant]['seconds']} s)", flush=True)
    write_json(O / f"{name}_record.json", rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimental", action="store_true")
    ap.add_argument("--verse", nargs="*", default=[])
    a = ap.parse_args()
    if a.experimental:
        job("Experimental", experimental_meshes_merged())
    for s in a.verse:
        job(s, {lv: read_vtk_polydata(RAW_ROOT / s / f"{s}_{lv}.vtk") for lv in COHORT[s]})
