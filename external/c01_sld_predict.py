"""C01 - Released SLD implementation (SpineToolkit SpineLib, code/ligament/sld_official.py, unchanged) on the
Experimental Dataset, with the settings of the primary evaluation (run_part2.py: medial centerline, LPS->RAS on input,
RAS->LPS on output, snapping to the input surface).

  --verify SUBJECT   rerun SLD on one subject of the Expert-Annotated Dataset and compare with the stored SLD output of
                     the primary evaluation (part2_patient_loso_14/outputs/predictions_sld.csv); checks that this
                     installation reproduces the released pipeline before it is applied to new meshes
  --experimental     run SLD once on the five lumbar outer surfaces of the Experimental Dataset (SLD has no training
                     step, so there are no folds); no reference file is opened

Outputs: outputs/c01_sld/{verify_<SUBJECT>.json, predictions_sld.csv, sld_run_record.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, point_triangle_distance, sha256, write_json

BASE = BASE                       # working copy holding the verified SpineLib files
sys.path.insert(0, str(BASE / "code" / "ligament"))      # sld_official resolves SpineLib relative to its own file
import sld_official  # noqa: E402
from data_io import RAW_ROOT, read_vtk_polydata  # noqa: E402

O = out_dir("c01_sld")
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def match(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    r, c = linear_sum_assignment(d)
    return d[r, c]


def verify(subj):
    t0 = time.time()
    out = sld_official.run_subject({lv: read_vtk_polydata(RAW_ROOT / subj / f"{subj}_{lv}.vtk") for lv in COHORT[subj]}, medial=True)
    diag = out.pop("_diag")
    stored = pd.read_csv(BASE / "part2_patient_loso_14" / "outputs" / "predictions_sld.csv")
    stored = stored[stored.patient == subj]
    rows = []
    for lv in COHORT[subj]:
        for lig in CLASSES:
            new = out.get(lv, {}).get(lig)
            old = stored[(stored.level == lv) & (stored.ligament == lig)].sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
            if new is None or not len(old):
                rows.append({"level": lv, "ligament": lig, "n_new": 0 if new is None else len(new), "n_stored": len(old), "max_dev_mm": None})
                continue
            dev = match(np.asarray(new, float), old)
            rows.append({"level": lv, "ligament": lig, "n_new": len(new), "n_stored": len(old), "max_dev_mm": float(dev.max()), "mean_dev_mm": float(dev.mean())})
    df = pd.DataFrame(rows)
    res = {"subject": subj, "seconds": round(time.time() - t0, 1), "sld_errors": diag["errors"], "case_ligaments": len(df),
           "same_point_count": int((df.n_new == df.n_stored).sum()),
           "max_deviation_mm": float(df.max_dev_mm.max()) if df.max_dev_mm.notna().any() else None,
           "median_case_max_deviation_mm": float(df.max_dev_mm.median()) if df.max_dev_mm.notna().any() else None,
           "per_case": df.to_dict("records")}
    write_json(O / f"verify_{subj}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=1))


def experimental():
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0_ = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    meshes, hashes = {}, {}
    for lv in LEVELS:
        f = OUT / "a01_audit" / f"{lv}_outer_recon.stl"
        m = trimesh.load(f, process=False)
        meshes[lv] = (np.asarray(m.vertices, float) @ R0.T + t0_, np.asarray(m.faces, np.int64))
        hashes[lv] = sha256(f)
    t0 = time.time()
    out = sld_official.run_subject(meshes, medial=True)
    diag = out.pop("_diag")
    rows, checks = [], []
    for lv in LEVELS:
        tree = cKDTree(meshes[lv][0])
        tri = meshes[lv][0][meshes[lv][1]]
        for lig in CLASSES:
            p = out.get(lv, {}).get(lig)
            if p is None:
                checks.append({"level": lv, "ligament": lig, "n": 0})
                continue
            p = np.asarray(p, float)
            for i, q in enumerate(p):
                rows.append({"fold": "none (no training)", "method": "SLD", "level": lv, "ligament": lig, "point_index": i, "x": q[0], "y": q[1], "z": q[2]})
            near = tree.query(p, k=1)[1]
            cand = np.unique(np.where(np.isin(meshes[lv][1], np.unique(np.concatenate([tree.query_ball_point(q, 6.0) for q in p]))).any(1))[0])
            dsurf, _ = point_triangle_distance(p, tri[cand]) if len(cand) else (np.full(len(p), np.nan), None)
            checks.append({"level": lv, "ligament": lig, "n": len(p), "max_dist_to_input_surface_mm": float(np.max(dsurf)),
                           "max_dist_to_input_vertex_mm": float(tree.query(p)[0].max())})
    pred = pd.DataFrame(rows)
    pred.to_csv(O / "predictions_sld.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(O / "sld_output_checks.csv", index=False)
    rec = {"seconds": round(time.time() - t0, 1), "sld_errors": diag["errors"], "levels_processed": diag["levels"], "keys_per_level": diag.get("keys"),
           "centerline_variant": diag["centerline_variant"], "surfaces_sha256": hashes, "frame": frame,
           "settings": "sld_official.run_subject(medial=True): pyACVD remeshing (subdivide 3, 5000 clusters), 10 smoothing iterations, hole filling (1000), "
                       "cleaning, Spine(max_angle=60), shape decomposition without lamina, LigamentLandmarks, snapping to the input surface; LPS->RAS->LPS",
           "missing_case_ligaments": ck[ck.n == 0][["level", "ligament"]].to_dict("records"),
           "points_per_class": pred.groupby("ligament").size().to_dict(), "predictions_sha256": sha256(O / "predictions_sld.csv"),
           "reference_files_opened": False, "spinelib_stdout_tail": diag.get("stdout_tail", "")}
    write_json(O / "sld_run_record.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("frame", "spinelib_stdout_tail")}, indent=1))
    print(rec["spinelib_stdout_tail"][-2500:])
    print(ck.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify")
    ap.add_argument("--experimental", action="store_true")
    a = ap.parse_args()
    if a.verify:
        verify(a.verify)
    if a.experimental:
        experimental()
