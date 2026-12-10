"""A06 - Frozen-model prediction on the five ANSYS vertebrae (GCZ, GCZ + projection, GCZ-RL).

For each of the three primary LOSO folds the fold exactly as archived is used:
  * thresholds (calibrated zones), atlases, fallback template: the fold's two training subjects;
  * residual models, class-specific Extra Trees configuration, blend weight and correction radius:
    the fold bundle written by run_part2.py in the baseline reproduction (baseline/repo), which
    reproduces the archived predictions (a05);
  * GCZ geometry for the external vertebrae is computed with the original predict_case settings,
    seeds 1000 + level index exactly as for a held-out subject (run_part2.gcz_predict).
The reference locations are never read here: every file opened by this script is logged and
checked.  Nothing is tuned; no fold, seed or transform is chosen from external results.
Surface input: from 29 November 2026 one entry per surface point (external_vertices), as in the primary evaluation; the earlier run passed
the STL triangle list with every vertex repeated for each incident triangle (outputs/a06_predict_triangle_soup_20261129, external/c29).
"""
from __future__ import annotations

import builtins
import io
import json
import time

import joblib
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import BASE, FINAL, MS_DIR, LEVELS, LIGAMENTS, OUT, out_dir, sha256, write_json

OPENED = []
_open = builtins.open
_io_open = io.open


def _logged_open(file, *a, **k):
    OPENED.append(str(file))
    return _open(file, *a, **k)


builtins.open = _logged_open
io.open = _logged_open

import cases  # noqa: E402
import gcz  # noqa: E402
import gczrl  # noqa: E402
from data_io import SOURCE_ID  # noqa: E402

import sys  # noqa: E402
# seed offset k (robustness analysis): all ICP seeds shifted by 10000 * k, as in paper/icp_seed_sensitivity.py
OFFSET = int(sys.argv[sys.argv.index("--offset") + 1]) if "--offset" in sys.argv else 0
SOUP = "--triangle-soup" in sys.argv   # earlier run of 29 November 2026: every vertex repeated for each incident triangle
O = (out_dir("a06_predict_triangle_soup_20261129") if SOUP else
     out_dir("a06_predict") if OFFSET == 0 else out_dir(f"a06_predict/seed_offset_{OFFSET}"))
BASE = BASE
MODELS = BASE / "part2_patient_loso_14" / "outputs" / "models"
FOLDS = json.loads((BASE / "part2_patient_loso_14" / "outputs" / "fold_details.json").read_text())
COHORT = {"S01": ["L1", "L2", "L3", "L4", "L5"], "S02": ["L1", "L2", "L3", "L4"], "S03": ["L1", "L2", "L3", "L4", "L5"]}
gczrl.SIDE_LOCKED = {"ITL", "CL"}
FORBIDDEN = ("a03_reference", "annotation_review", "unique_endpoint_locations", "intervertebral_endpoints",
             "endpoints_all", "surface_gaps", "springs_all")


def external_vertices_triangle_soup():
    """Input of the earlier run (before 29 November 2026): the STL loaded without merging, so that every vertex appears once per incident
    triangle (six entries per surface point). Kept only to reproduce that run (external/c28, c30)."""
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    out = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        v = np.asarray(m.vertices, float) @ R.T + t
        v.setflags(write=False)
        out[lv] = (v, np.asarray(m.faces))
    return out, frame


def external_vertices():
    """One entry per surface point, the input format of the primary evaluation (cases.mesh(..., "vtk")): the repeated vertices of the STL
    triangle list are merged (np.unique; identical to trimesh process=True). Reported run from 29 November 2026 (external/c29)."""
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    out = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        v0 = np.asarray(m.vertices, float)
        u, inv = np.unique(v0, axis=0, return_inverse=True)
        assert len(v0) == 6 * len(u), (lv, len(v0), len(u))
        v = u @ R.T + t
        v.setflags(write=False)
        out[lv] = (v, inv.reshape(-1)[np.asarray(m.faces)])
    return out, frame


def predict_one(v, atlas, thr, fb, s):
    """predict_case of gcz.py, unrolled to also return the full-ICP transform and residual."""
    rng = np.random.default_rng(400 + s)
    keys = list(atlas)
    best_key, best_res = gcz.select_atlas(v, {k: atlas[k]["verts"] for k in keys}, [300 + s + j for j in range(len(keys))], rng)
    av = atlas[best_key]["verts"]
    r, t = gcz.icp(av, v, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s)
    pred = gcz.predict_from_alignment(v, r, t, av, atlas[best_key].get("gt") or {}, thr, fb)
    full_res = float(cKDTree(v).query(gcz.apply(r, t, av))[0].mean())
    return pred, best_key, best_res, full_res, r, t


def main():
    ext, frame = external_vertices_triangle_soup() if SOUP else external_vertices()
    rows, diag, zones = [], [], []
    hashes = {"frame": sha256(OUT / "a02_frame" / "frame.json"),
              "surfaces": {lv: sha256(OUT / "a01_audit" / f"{lv}_outer_recon.stl") for lv in LEVELS}, "fold_bundles": {}}
    t_all = time.time()
    for fold in FOLDS:
        tag = fold["fold"]
        bundle_path = MODELS / f"{tag}_extra_trees.joblib"
        hashes["fold_bundles"][tag] = sha256(bundle_path)
        b = joblib.load(bundle_path)
        keys = [(SOURCE_ID[s], lv) for s in fold["training_subjects"] for lv in COHORT[s]]
        train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in keys}
        thr = gcz.build_thresholds(train)
        assert json.dumps(thr, sort_keys=True) == json.dumps(b["thresholds"], sort_keys=True), "thresholds differ from the fold bundle"
        ctx = gczrl.Context(thresholds=b["thresholds"], bench_norm=b["benchmark_prior"])
        ref = next(k for k in keys if k[1] == "L3")
        fb = gcz.build_fallback_template(train, ref, dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
        sel, models, radius = b["selection"], b["models"], b["correction_radius_mm"]
        for lig in LIGAMENTS:   # the bundle must be the archived selection
            assert sel[lig][0] == fold["selection"][lig]["extra_trees"] and np.isclose(sel[lig][1], fold["selection"][lig]["alpha"])
        for i, lv in enumerate(LEVELS):
            v, _ = ext[lv]
            key = ("ANSYS", lv)
            t0 = time.time()
            base, best, qres, fres, r, t = predict_one(v, train, thr, fb, 1000 + i + 10000 * OFFSET)
            preds = {"GCZ": base, "GCZ + projection": {}, "GCZ-RL": {}}
            for lig, gp in base.items():
                if gp is None:
                    continue
                preds["GCZ + projection"][lig] = gczrl.project_to_zone(ctx, v, gp, lig, ref=gp)
                name, alpha = sel[lig][0], sel[lig][1]
                corr = gczrl.corrected_points(ctx, models[name], radius[lig], key, v, gp, lig)
                preds["GCZ-RL"][lig] = gczrl.blend(ctx, gp, corr, alpha, v, lig)
                zs = ctx.zone(v, lig)
                zones.append({"fold": tag, "level": lv, "ligament": lig, "zone_vertices": len(zs),
                              "zone_vertex_fraction": len(zs) / len(v), "n_gcz_points": len(gp)})
            for m, pr in preds.items():
                for lig, pts in pr.items():
                    if pts is None:
                        continue
                    for j, p in enumerate(np.atleast_2d(pts)):
                        rows.append({"fold": tag, "method": m, "level": lv, "ligament": lig, "point_index": j,
                                     "x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
            ctx.kd_cache.clear()
            diag.append({"fold": tag, "level": lv, "seed": 1000 + i + 10000 * OFFSET, "atlas": f"{best[0]}_{best[1]}",
                         "atlas_code": f"{dict((v_, k_) for k_, v_ in SOURCE_ID.items())[best[0]]}_{best[1]}",
                         "quick_icp_residual_mm": qres, "full_icp_residual_mm": fres,
                         "icp_rotation_angle_deg": float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))),
                         "icp_translation_mm": float(np.linalg.norm(t)), "target_vertices": len(v),
                         "classes_predicted": sum(1 for x in base.values() if x is not None),
                         "seconds": round(time.time() - t0, 1)})
            print(tag, lv, diag[-1]["atlas_code"], f"{qres:.2f}/{fres:.2f} mm", flush=True)
    pd.DataFrame(rows).to_csv(O / "predictions.csv", index=False)
    pd.DataFrame(diag).to_csv(O / "atlas_diagnostics.csv", index=False)
    pd.DataFrame(zones).to_csv(O / "zone_sizes.csv", index=False)
    bad = [p for p in OPENED if any(f in p for f in FORBIDDEN)]
    assert not bad, f"reference files were opened during inference: {bad}"
    write_json(O / "run_record.json", {"seconds": round(time.time() - t_all), "hashes": hashes,
                                       "files_opened": sorted(set(OPENED)), "reference_files_opened": bad,
                                       "frame": frame["rotation"], "translation_mm": frame["translation_mm"],
                                       "side_locked": sorted(gczrl.SIDE_LOCKED), "n_jobs": gczrl.N_JOBS})
    print("predictions written; reference files opened:", len(bad))


if __name__ == "__main__":
    main()
