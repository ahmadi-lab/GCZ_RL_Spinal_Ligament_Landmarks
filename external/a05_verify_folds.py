"""A05 - The three frozen folds reproduce the archived primary evaluation before any external use.

Check 1  The fold bundles of the baseline run (baseline/repo, commit 0eef943) carry the archived
         selection, blend weights and correction radii (fold_details.json).
Check 2  GCZ-RL code path used for the external vertebrae (a06): fed the archived GCZ geometry of
         each held-out vertebra, it must return the archived GCZ-RL predictions exactly.
Check 3  Fresh GCZ path used for the external vertebrae (seeds 1000 + i): on the 14 original
         held-out vertebrae its atlas choices must equal those of the documented fresh-ICP run
         (paper/outputs/icp_seed_sensitivity/offset_0.json), which is the environment behaviour
         reported in Supplementary S5/S13.
"""
from __future__ import annotations

import json
import pickle

import joblib
import numpy as np
import pandas as pd

from common import BASE, FINAL, MS_DIR, LIGAMENTS, out_dir, write_json

import cases  # noqa: E402
import gcz  # noqa: E402
import gczrl  # noqa: E402
from data_io import SOURCE_ID, SUBJECT_CODE  # noqa: E402
from metrics import coordinate_agreement, table_from_csv  # noqa: E402
from a06_predict import COHORT, predict_one  # noqa: E402

O = out_dir("a05_verify_folds")
BASE = BASE
P2 = BASE / "part2_patient_loso_14"
gczrl.SIDE_LOCKED = {"ITL", "CL"}


def main():
    folds = json.loads((P2 / "outputs" / "fold_details.json").read_text())
    archived = table_from_csv(P2 / "outputs" / "predictions_gczrl.csv")
    offset0 = json.loads((BASE / "paper" / "outputs" / "icp_seed_sensitivity" / "offset_0.json").read_text())
    res = {"check1_bundle_matches_archived_fold": {}, "check2_gczrl_path": {}, "check3_fresh_gcz_atlas": {}}
    mine = {}
    for fold in folds:
        tag = fold["fold"]
        b = joblib.load(P2 / "outputs" / "models" / f"{tag}_extra_trees.joblib")
        ok = all(b["selection"][l][0] == fold["selection"][l]["extra_trees"] and np.isclose(b["selection"][l][1], fold["selection"][l]["alpha"])
                 and np.isclose(b["correction_radius_mm"][l], fold["correction_radius_mm"][l]) for l in LIGAMENTS)
        res["check1_bundle_matches_archived_fold"][tag] = bool(ok)
        ctx = gczrl.Context(thresholds=b["thresholds"], bench_norm=b["benchmark_prior"])
        geo = pickle.loads((P2 / "checkpoints" / f"{tag}_gcz.pkl").read_bytes())
        held = fold["held_out_subject"]
        for key, base in geo["test_gcz"].items():
            v = cases.mesh(*key, "vtk")
            out = {}
            for lig, gp in (base or {}).items():
                if gp is None:
                    continue
                name, alpha = b["selection"][lig][0], b["selection"][lig][1]
                corr = gczrl.corrected_points(ctx, b["models"][name], b["correction_radius_mm"][lig], key, v, gp, lig)
                out[lig] = gczrl.blend(ctx, gp, corr, alpha, v, lig)
            mine[key] = out
        # check 3: fresh GCZ on the held-out vertebrae with the external code path
        keys = [(SOURCE_ID[s], lv) for s in fold["training_subjects"] for lv in COHORT[s]]
        train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in keys}
        thr = gcz.build_thresholds(train)
        fb = gcz.build_fallback_template(train, next(k for k in keys if k[1] == "L3"), dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
        for i, lv in enumerate(COHORT[held]):
            key = (SOURCE_ID[held], lv)
            _, best, qres, fres, _, _ = predict_one(cases.mesh(*key, "vtk"), train, thr, fb, 1000 + i)
            code = f"{held}_{lv}"
            got = f"{SUBJECT_CODE[best[0]]}_{best[1]}"
            want = offset0["atlas"][code].split()[0]
            stored = fold["test_atlas_choice"][code].split()[0]
            res["check3_fresh_gcz_atlas"][code] = {"fresh_atlas": got, "offset0_atlas": want, "stored_checkpoint_atlas": stored,
                                                   "quick_residual_mm": round(qres, 3), "equal_to_offset0": got == want}
            print(code, got, want, stored, flush=True)
    agree = coordinate_agreement(archived, mine)      # both keyed by (source patient id, level)
    res["check2_gczrl_path"] = agree
    res["all_checks_pass"] = (all(res["check1_bundle_matches_archived_fold"].values())
                              and agree["identical_sets_tol_1um"] == agree["case_ligament_sets_compared"] and agree["sets_missing_in_one"] == 0
                              and all(x["equal_to_offset0"] for x in res["check3_fresh_gcz_atlas"].values()))
    res["fresh_atlas_differs_from_stored"] = sorted(k for k, x in res["check3_fresh_gcz_atlas"].items()
                                                    if x["fresh_atlas"] != x["stored_checkpoint_atlas"])
    write_json(O / "fold_verification.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "check3_fresh_gcz_atlas"}, indent=1))


if __name__ == "__main__":
    main()
