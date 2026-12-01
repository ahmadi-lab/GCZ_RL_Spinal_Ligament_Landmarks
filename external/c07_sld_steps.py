"""C07 - Released SLD with each ligament detection step isolated.

The released LigamentLandmarks.__init__ runs six detection routines in a fixed order (ALL/PLL, CL, ISL, LF, ITL, SSL)
inside one try block, so an error in one routine also cancels every later routine. This harness calls the same released
routines, in the same order and with the same arguments, each in its own try block. ISL, ITL, and SSL use only the shape
decomposition; LF uses the CL landmarks and is therefore unavailable whenever CL fails. Nothing in SpineLib is modified.
Preprocessing, coordinate conversion, and snapping are those of code/ligament/sld_official.py.

  --verify SUBJECT   on a subject of the Expert-Annotated Dataset (no routine fails there) the harness must reproduce
                     the stored SLD output of the primary evaluation exactly
  --experimental     the five vertebrae of the Experimental Dataset
Outputs: outputs/c07_sld_steps/{verify_<SUBJECT>.json, predictions_sld_steps.csv, run_record.json}
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import traceback

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import linear_sum_assignment

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, sha256, write_json

sys.path.insert(0, str(BASE / "code" / "ligament"))
import sld_official as so  # noqa: E402
from data_io import RAW_ROOT, read_vtk_polydata  # noqa: E402

O = out_dir("c07_sld_steps")
STEPS = [("ALL_PLL", 7), ("CL", 4), ("ISL", 7), ("LF", 3), ("ITL", 1), ("SSL", 1)]   # order and counts of LigamentLandmarks.__init__
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def run_subject_steps(levels_meshes):
    SpineLib, conv, _ = so._load_spinelib(True)
    import matplotlib.pyplot as plt
    levels = sorted(levels_meshes, key=so.LIB_IDS.index)
    raw_ras = {lv: so._polydata(levels_meshes[lv][0] * so.LPS_TO_RAS, levels_meshes[lv][1]) for lv in levels}
    geoms = []
    for lv in levels:
        g = conv.polydata_remesh(raw_ras[lv], subdivide=3, clusters=5000)
        g = conv.polydata_smooth(g, iterations=10)
        g = conv.polydata_fillHoles(g, maximumHoleSize=1000.0)
        geoms.append(conv.polydata_clean(g))
    pbm = SpineLib.ProgressBarManager(layout=None)
    steps = {}
    with contextlib.redirect_stdout(io.StringIO()):
        spine = SpineLib.Spine(geometries=geoms, indices=[so.LIB_IDS.index(lv) for lv in levels], max_angle=60.0)
        for vt in spine.vertebrae:
            plt.close("all")
            vt.get_shape_decomposition(progressBarManager=pbm, with_lamina=False)
        LL = SpineLib.LigamentLandmarks.__new__(SpineLib.LigamentLandmarks)
        LL.progressBarManager = pbm
        for name, num in STEPS:
            try:
                plt.close("all")
                getattr(LL, f"_detect_{name}")(spine, num, pbm)
                steps[name] = "ok"
            except Exception as e:
                steps[name] = f"{type(e).__name__}: {e}"
                traceback.print_exc(file=io.StringIO())
    out = {}
    for vt in spine.vertebrae:
        lm = vt.ligament_landmarks or {}
        res = {}
        for lig, keys in so.KEY_MAP.items():
            parts = [np.asarray(conv.find_closest_points(raw_ras[vt.name], so._as_points(lm.get(k))), float).reshape(-1, 3)
                     for k in keys if so._as_points(lm.get(k)) is not None]
            res[lig] = np.vstack(parts) * so.LPS_TO_RAS if parts else None
        out[vt.name] = res
    return out, steps


def verify(subj):
    t0 = time.time()
    out, steps = run_subject_steps({lv: read_vtk_polydata(RAW_ROOT / subj / f"{subj}_{lv}.vtk") for lv in COHORT[subj]})
    stored = pd.read_csv(BASE / "part2_patient_loso_14" / "outputs" / "predictions_sld.csv")
    stored = stored[stored.patient == subj]
    dev, same = [], 0
    for lv in COHORT[subj]:
        for lig in CLASSES:
            a = out.get(lv, {}).get(lig)
            b = stored[(stored.level == lv) & (stored.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
            if a is None or not len(b):
                continue
            same += len(a) == len(b)
            d = np.linalg.norm(a[:, None] - b[None], axis=2)
            r, c = linear_sum_assignment(d)
            dev.append(float(d[r, c].max()))
    res = {"subject": subj, "steps": steps, "case_classes_compared": len(dev), "same_point_count": same, "max_deviation_mm": max(dev),
           "seconds": round(time.time() - t0, 1)}
    write_json(O / f"verify_{subj}.json", res)
    print(json.dumps(res, indent=1))


def experimental():
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    meshes = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        meshes[lv] = (np.asarray(m.vertices, float) @ R0.T + t0, np.asarray(m.faces, np.int64))
    out, steps = run_subject_steps(meshes)
    rows = []
    for lv in LEVELS:
        for lig in CLASSES:
            p = out.get(lv, {}).get(lig)
            for i, q in enumerate([] if p is None else p):
                rows.append({"fold": "none (no training)", "method": "SLD", "level": lv, "ligament": lig, "point_index": i, "x": q[0], "y": q[1], "z": q[2]})
    pred = pd.DataFrame(rows)
    pred.to_csv(O / "predictions_sld_steps.csv", index=False)
    old = pd.read_csv(OUT / "c01_sld" / "predictions_sld.csv")
    same_allpll = all(np.allclose(pred[(pred.level == lv) & (pred.ligament == l)].sort_values("point_index")[["x", "y", "z"]].to_numpy(),
                                  old[(old.level == lv) & (old.ligament == l)].sort_values("point_index")[["x", "y", "z"]].to_numpy(), atol=1e-9)
                      for lv in LEVELS for l in ("ALL", "PLL"))
    rec = {"steps": steps, "points_per_class": pred.groupby("ligament").size().to_dict(),
           "classes_per_level": {lv: sorted(pred[pred.level == lv].ligament.unique()) for lv in LEVELS},
           "ALL_PLL_identical_to_c01": bool(same_allpll), "predictions_sha256": sha256(O / "predictions_sld_steps.csv"), "reference_files_opened": False}
    write_json(O / "run_record.json", rec)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify")
    ap.add_argument("--experimental", action="store_true")
    a = ap.parse_args()
    if a.verify:
        verify(a.verify)
    if a.experimental:
        experimental()
