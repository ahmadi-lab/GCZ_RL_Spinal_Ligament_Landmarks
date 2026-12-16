"""Validation of the primary evaluation: fold audit, point-level class analysis, and sensitivity analyses.

GCZ-RL is not changed. Every analysis uses the method code of code/ligament, the fold definitions of
part2_patient_loso_14/run_part2.py, the expert reference annotations, and the matching rule of
code/ligament/metrics.py (one-to-one Hungarian matching; Pass@5 = matched pairs within 5 mm).

Modes
  audit           fold isolation of the primary evaluation, checked from the saved artifacts
  ligaments       point-level errors of GCZ, GCZ-RL and SLD (archived registrations): per class, per subject and
                  class, per case, deteriorations and failure cases; the same per class for the complete
                  recomputation of the registrations (paper/outputs/sensitivity_fresh_icp)
  et_seeds K ...  random states of the Extra Trees shifted by K; archived registrations; inner model selection,
                  training and prediction repeated completely (K = 0 must reproduce the archived predictions)
  atlas           every admissible atlas (every vertebra of the two training subjects) for every held-out
                  vertebra; full ICP with the seed of the method; frozen fold models
  icp_seeds K ... seed of the full ICP shifted by K * 10000 with the archived atlas; frozen fold models
  mesh            predefined perturbations of the held-out mesh (surface file format, vertex subsampling,
                  Gaussian vertex noise, Taubin smoothing); frozen fold models; archived atlas kept, and atlas
                  selected again by quick ICP on the perturbed mesh
  summary         summary tables (CSV, JSON, LaTeX rows) of all modes

"Frozen fold models" are the Extra Trees, blend weights and correction bounds saved by the primary evaluation
(part2_patient_loso_14/outputs/models); nothing is refitted and no held-out annotation is read before scoring.
Outputs: paper/outputs/validation/
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
P2 = REPO / "part2_patient_loso_14"
OUT = REPO / "paper" / "outputs" / "validation"
sys.path.insert(0, str(REPO / "code" / "ligament"))
sys.path.insert(0, str(P2))
import cases  # noqa: E402
import gcz  # noqa: E402
import gczrl  # noqa: E402
import run_part2  # noqa: E402  (sets gczrl.SIDE_LOCKED = {"ITL", "CL"} as in the primary evaluation)
from data_io import LIGAMENTS, RAW_ROOT, SUBJECT_CODE, case_code, read_vtk_polydata  # noqa: E402
from metrics import PASS_MM, evaluate, table_from_csv  # noqa: E402

COHORT = run_part2.COHORT
CODE_SUBJECT = {v: k for k, v in SUBJECT_CODE.items()}
SEED_STEP = 10_000
SLD_MACRO = float(pd.read_csv(P2 / "outputs" / "table_P2_2_overall.csv").set_index("method").loc["SLD", "MAE_mm"])   # 3D Slicer + SlicerVMTK
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


def key_of(code):                       # "S01_L3" -> ("Verse005", "L3")
    s, lv = code.split("_")
    return CODE_SUBJECT[s], lv


def keys_of(subjects):
    return [(s, lv) for s in subjects for lv in COHORT[s]]


def write_csv(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)


def write_json(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- scoring
def case_table(pred, method):
    gt = {k: cases.landmarks(*k) for k in pred}
    df = evaluate(pred, gt, method, subject_of=lambda k: SUBJECT_CODE[k[0]])
    df["case"] = [f"{SUBJECT_CODE[c.split('_')[0]]}_{c.split('_')[1]}" for c in df.case]     # S01_L1 style
    return df


def macro(df):
    ok = df[~df.missing_prediction]
    return float(ok.groupby("ligament").mae_mm.mean().reindex(LIGAMENTS).mean())


def scores(df):
    ok = df[~df.missing_prediction]
    return {"macro_mae_mm": macro(df),
            "pass5_case_avg_pct": float(ok.groupby("ligament").pass5.mean().reindex(LIGAMENTS).mean()),
            "by_subject": {s: macro(x) for s, x in df.groupby("subject")},
            "by_class": {k: float(v) for k, v in ok.groupby("ligament").mae_mm.mean().items()},
            "missing_case_ligaments": int(df.missing_prediction.sum())}


def archived_predictions():
    o = P2 / "outputs"
    return {m: table_from_csv(o / f) for m, f in
            (("GCZ", "predictions_gcz.csv"), ("GCZ-RL", "predictions_gczrl.csv"), ("SLD", "predictions_sld.csv"))}


def max_dev(a, b):
    """Largest coordinate deviation between two prediction dictionaries (inf if the point sets differ)."""
    worst = 0.0
    for k in set(a) | set(b):
        for lig in set(a.get(k) or {}) | set(b.get(k) or {}):
            pa, pb = (a.get(k) or {}).get(lig), (b.get(k) or {}).get(lig)
            if pa is None or pb is None:
                if not (pa is None and pb is None):
                    return float("inf")
                continue
            pa, pb = np.atleast_2d(pa), np.atleast_2d(pb)
            if pa.shape != pb.shape:
                return float("inf")
            d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
            ri, ci = linear_sum_assignment(d)
            worst = max(worst, float(d[ri, ci].max()))
    return worst


# --------------------------------------------------------------------------------------- frozen folds
FOLDS = {}


def fold(test_subject):
    """Everything a held-out vertebra needs, rebuilt from the training subjects and the saved fold model."""
    if test_subject in FOLDS:
        return FOLDS[test_subject]
    train_subjects = [s for s in COHORT if s != test_subject]
    train_keys, test_keys = keys_of(train_subjects), keys_of([test_subject])
    tag = f"fold_held_{SUBJECT_CODE[test_subject]}"
    art = joblib.load(P2 / "outputs" / "models" / f"{tag}_extra_trees.joblib")
    train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in train_keys}
    ctx = gczrl.make_context(train)
    zone_data = cases.train_dict(train_keys, "vtk")
    thr = gcz.build_thresholds(zone_data)
    ref = next((k for k in train_keys if k[1] == "L3"), train_keys[0])
    fb = gcz.build_fallback_template(zone_data, ref, dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
    details = {f["held_out_subject"]: f for f in json.loads((P2 / "outputs" / "fold_details.json").read_text())}
    archived_atlas = {key_of(c): key_of(v.split()[0]) for c, v in details[SUBJECT_CODE[test_subject]]["test_atlas_choice"].items()}
    F = {"subject": test_subject, "tag": tag, "train_keys": train_keys, "test_keys": test_keys,
         "ctx": ctx, "thr": thr, "fb": fb, "models": art["models"], "sel": art["selection"],
         "radius": art["correction_radius_mm"], "archived_atlas": archived_atlas,
         "atlas": {k: train[k] for k in train_keys},
         "thresholds_equal_saved": json.dumps(ctx.thresholds, sort_keys=True, default=str)
         == json.dumps(art["thresholds"], sort_keys=True, default=str)}
    FOLDS[test_subject] = F
    return F


def index_of(F, key):
    return F["test_keys"].index(key)


def transfer(F, key, v, atlas_key, full_seed_shift=0):
    """GCZ of one held-out vertebra with a given atlas: full ICP (seed of the method) and snapping."""
    s = 1000 + index_of(F, key)
    av = F["atlas"][atlas_key]["verts"]
    r, t = gcz.icp(av, v, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s + full_seed_shift)
    return gcz.predict_from_alignment(v, r, t, av, F["atlas"][atlas_key]["gt"] or {}, F["thr"], F["fb"])


def quick_residuals(F, key, v):
    """Quick-ICP residual of every candidate atlas, with the seeds of gcz.select_atlas."""
    s = 1000 + index_of(F, key)
    rng = np.random.default_rng(400 + s)
    kd = cKDTree(v)
    out = {}
    for j, (k, d) in enumerate(F["atlas"].items()):
        av = d["verts"]
        rq, tq = gcz.icp(av, v, n_sub=1200, max_iter=40, tol=1e-5, seed=300 + s + j)
        idx = rng.choice(len(av), min(1200, len(av)), replace=False)
        out[k] = float(kd.query(gcz.apply(rq, tq, av[idx]))[0].mean())
    return out


def refine(F, key, v, gp_by_lig):
    """GCZ-RL with the frozen fold model: clipped correction, blend weight of the fold, side-locked projection."""
    F["ctx"].kd_cache.clear()          # the neighbour cache is keyed by vertebra; meshes may be perturbed
    out = {}
    for lig in LIGAMENTS:
        gp = (gp_by_lig or {}).get(lig)
        if gp is None:
            continue
        name, alpha, _ = F["sel"][lig]
        corr = gczrl.corrected_points(F["ctx"], F["models"][name], F["radius"][lig], key, v, gp, lig)
        out[lig] = gczrl.blend(F["ctx"], gp, corr, alpha, v, lig)
    F["ctx"].kd_cache.clear()
    return out


# ------------------------------------------------------------------------------------------------ audit
def mode_audit():
    details = json.loads((P2 / "outputs" / "fold_details.json").read_text())
    rows, ok_all = [], True
    for f in details:
        held = f["held_out_subject"]
        train = set(f["training_subjects"])
        test_v, train_v = set(f["test_vertebrae"]), set(f["training_vertebrae"])
        atl = [v.split()[0] for v in f["test_atlas_choice"].values()]
        geo = __import__("pickle").loads((P2 / "checkpoints" / f"{f['fold']}_gcz.pkl").read_bytes())
        tr_atl = {case_code(*k): v.split()[0] for k, v in geo["train_atlas"].items()}
        checks = {
            "held-out subject not among the training subjects": held not in train,
            "no vertebra both in training and test": not (test_v & train_v),
            "training vertebrae belong to the training subjects only": all(v.split("_")[0] in train for v in train_v),
            "test vertebrae are all vertebrae of the held-out subject": test_v == {case_code(CODE_SUBJECT[held], lv) for lv in COHORT[CODE_SUBJECT[held]]},
            "every test atlas is a training vertebra": all(a in train_v for a in atl),
            "training-side GCZ uses an atlas of the other training subject": all(a.split("_")[0] != v.split("_")[0] and a.split("_")[0] in train for v, a in tr_atl.items()),
            "saved test GCZ covers exactly the held-out vertebrae": {case_code(*k) for k in geo["test_gcz"]} == test_v,
            "saved training GCZ covers exactly the training vertebrae": {case_code(*k) for k in geo["train_gcz"]} == train_v,
            "held-out annotations not read before evaluation (run record)": f.get("held_out_annotations_read_before_evaluation") is False,
        }
        for name, val in checks.items():
            rows.append({"fold": f["fold"], "check": name, "passed": bool(val)})
            ok_all &= bool(val)
    # training sample counts recomputed from the training subjects alone
    for f in details:
        held = CODE_SUBJECT[f["held_out_subject"]]
        train_keys = keys_of([s for s in COHORT if s != held])
        geo = __import__("pickle").loads((P2 / "checkpoints" / f"{f['fold']}_gcz.pkl").read_bytes())
        train = {k: {"verts": cases.mesh(*k, "vtk"), "gt": cases.landmarks(*k)} for k in train_keys}
        ctx = gczrl.make_context(train)
        X, _, _ = gczrl.training_samples(ctx, train_keys, lambda k: cases.mesh(*k, "vtk"),
                                         lambda k: geo["train_gcz"].get(k), lambda k: train[k]["gt"])
        val = len(X) == f["training_samples"]
        rows.append({"fold": f["fold"], "check": f"residual training samples from training subjects only ({len(X)})", "passed": bool(val)})
        ok_all &= bool(val)
    # same references and matching rule for all three methods
    pred = archived_predictions()
    tabs = {m: case_table(p, m) for m, p in pred.items()}
    same_ref = all((tabs[m][["case", "ligament", "n_ref"]].sort_values(["case", "ligament"]).to_numpy()
                    == tabs["GCZ"][["case", "ligament", "n_ref"]].sort_values(["case", "ligament"]).to_numpy()).all() for m in tabs)
    rows.append({"fold": "all", "check": "same reference sets (98 case-classes, identical point counts) for GCZ, GCZ-RL and SLD", "passed": bool(same_ref)})
    rows.append({"fold": "all", "check": "no missing prediction for any method", "passed": all(int(t.missing_prediction.sum()) == 0 for t in tabs.values())})
    leak = json.loads((P2 / "outputs" / "table_P2_5_leakage_test.json").read_text())
    rows.append({"fold": "S02", "check": "leakage test: predictions identical with true and corrupted held-out annotations (archived record)",
                 "passed": float(leak["max_abs_coordinate_difference_mm"]) == 0.0 and bool(leak["predictions_unchanged"])})
    sc = {m: round(macro(t), 3) for m, t in tabs.items()}
    rows.append({"fold": "all", "check": f"macro MAE recomputed from saved predictions {sc}", "passed": sc == {"GCZ": 2.879, "GCZ-RL": 2.15, "SLD": round(SLD_MACRO, 3)}})
    df = pd.DataFrame(rows)
    write_csv(df, "fold_audit.csv")
    log(f"audit: {int(df.passed.sum())}/{len(df)} checks passed")
    return bool(df.passed.all())


# -------------------------------------------------------------------------------------------- ligaments
def point_errors(pred, method):
    rows = []
    for k in sorted(pred):
        gt = cases.landmarks(*k) or {}
        for lig in LIGAMENTS:
            g, p = gt.get(lig), (pred.get(k) or {}).get(lig)
            if g is None or len(g) == 0 or p is None or len(p) == 0:
                continue
            p, g = np.atleast_2d(p), np.atleast_2d(g)
            d = np.linalg.norm(p[:, None] - g[None], axis=2)
            ri, ci = linear_sum_assignment(d)
            for a, b in zip(ri, ci):
                rows.append({"method": method, "subject": SUBJECT_CODE[k[0]], "case": case_code(*k), "ligament": lig,
                             "pred_index": int(a), "ref_index": int(b), "error_mm": float(d[a, b])})
    return pd.DataFrame(rows)


def class_summary(pts, cs):
    rows = []
    for (m, lig), g in pts.groupby(["method", "ligament"]):
        c = cs[(cs.method == m) & (cs.ligament == lig)]
        e = g.error_mm.to_numpy()
        rows.append({"method": m, "ligament": lig, "cases": int(len(c)), "matched_points": int(len(e)),
                     "reference_points": int(c.n_ref.sum()),
                     "mae_mm": float(c.mae_mm.mean()), "pooled_mean_mm": float(e.mean()),
                     "median_mm": float(np.median(e)), "q1_mm": float(np.percentile(e, 25)), "q3_mm": float(np.percentile(e, 75)),
                     "p90_mm": float(np.percentile(e, 90)), "max_mm": float(e.max()),
                     "pass5_case_avg_pct": float(c.pass5.mean()), "pass5_pooled_pct": float((e <= PASS_MM).mean() * 100)})
    df = pd.DataFrame(rows)
    df["ligament"] = pd.Categorical(df.ligament, LIGAMENTS)
    return df.sort_values(["method", "ligament"]).reset_index(drop=True)


def mode_ligaments():
    pred = archived_predictions()
    cs = pd.concat([case_table(p, m) for m, p in pred.items()], ignore_index=True)
    pts = pd.concat([point_errors(p, m) for m, p in pred.items()], ignore_index=True)
    write_csv(cs, "primary_case_class_metrics.csv")
    write_csv(pts, "primary_point_errors.csv")
    cls = class_summary(pts, cs)
    write_csv(cls, "primary_per_class.csv")
    # per subject and class
    sub = (cs.groupby(["method", "subject", "ligament"])
             .agg(cases=("mae_mm", "size"), matched_points=("n_matched", "sum"), mae_mm=("mae_mm", "mean"),
                  pass5_case_avg_pct=("pass5", "mean")).reset_index())
    med = pts.groupby(["method", "subject", "ligament"]).error_mm.median().rename("median_mm").reset_index()
    sub = sub.merge(med, on=["method", "subject", "ligament"])
    write_csv(sub, "primary_per_subject_class.csv")
    # macro per subject (convention of Table tab:loso_subject) with Pass@5
    subj = []
    for (m, s), g in cs.groupby(["method", "subject"]):
        subj.append({"method": m, "subject": s, "vertebrae": int(g.case.nunique()), "mae_mm": macro(g),
                     "pass5_case_avg_pct": float(g.groupby("ligament").pass5.mean().reindex(LIGAMENTS).mean())})
    write_csv(pd.DataFrame(subj), "primary_per_subject.csv")
    # paired differences per subject and class
    w = sub.pivot_table(index=["subject", "ligament"], columns="method", values="mae_mm").reset_index()
    w["GCZRL_minus_GCZ_mm"] = w["GCZ-RL"] - w["GCZ"]
    w["GCZRL_minus_SLD_mm"] = w["GCZ-RL"] - w["SLD"]
    write_csv(w, "primary_subject_class_differences.csv")
    cons = []
    for lig, g in w.groupby("ligament"):
        d, e = g.GCZRL_minus_GCZ_mm.to_numpy(), g.GCZRL_minus_SLD_mm.to_numpy()
        cons.append({"ligament": lig,
                     "subjects_GCZRL_lower_than_GCZ": int((d < -1e-9).sum()), "subjects_equal_GCZ": int((np.abs(d) <= 1e-9).sum()),
                     "subjects_GCZRL_higher_than_GCZ": int((d > 1e-9).sum()), "mean_diff_vs_GCZ_mm": float(d.mean()),
                     "min_diff_vs_GCZ_mm": float(d.min()), "max_diff_vs_GCZ_mm": float(d.max()),
                     "subjects_GCZRL_lower_than_SLD": int((e < 0).sum()), "mean_diff_vs_SLD_mm": float(e.mean())})
    cons = pd.DataFrame(cons)
    cons["ligament"] = pd.Categorical(cons.ligament, LIGAMENTS)
    write_csv(cons.sort_values("ligament"), "primary_class_consistency.csv")
    # case level, deteriorations and failure cases
    cw = cs.pivot_table(index=["subject", "case", "ligament"], columns="method", values="mae_mm").reset_index()
    cw["GCZRL_minus_GCZ_mm"] = cw["GCZ-RL"] - cw["GCZ"]
    details = json.loads((P2 / "outputs" / "fold_details.json").read_text())
    atlas = {c: v.split()[0] for f in details for c, v in f["test_atlas_choice"].items()}
    sel = {(f["held_out_subject"], l): (v["extra_trees"], v["alpha"]) for f in details for l, v in f["selection"].items()}
    cw["atlas"] = cw.case.map(atlas)
    cw["same_level_atlas"] = [a.split("_")[1] == c.split("_")[1] for a, c in zip(cw.atlas, cw.case)]
    cw["alpha"] = [sel[(s, l)][1] for s, l in zip(cw.subject, cw.ligament)]
    disp = []
    for _, r in cw.iterrows():
        k = key_of(r.case)
        a, b = np.atleast_2d(pred["GCZ"][k][r.ligament]), np.atleast_2d(pred["GCZ-RL"][k][r.ligament])
        d = np.linalg.norm(a - b, axis=1)          # point i of GCZ-RL is the refinement of point i of GCZ
        disp.append(float(d.mean()))
    cw["mean_correction_mm"] = disp
    cw["outcome"] = np.where(cw.GCZRL_minus_GCZ_mm < -1e-9, "improved", np.where(cw.GCZRL_minus_GCZ_mm > 1e-9, "deteriorated", "unchanged"))
    write_csv(cw, "primary_case_comparison.csv")
    fail = cw.sort_values("GCZ-RL", ascending=False).head(10)
    write_csv(fail, "primary_failure_cases.csv")
    # complete recomputation of the registrations (secondary; Supplementary S5)
    fr = pd.read_csv(REPO / "paper" / "outputs" / "sensitivity_fresh_icp" / "per_vertebra_per_ligament_metrics.csv")
    frc = (fr[~fr.missing_prediction].groupby(["method", "ligament"])
           .agg(cases=("mae_mm", "size"), mae_mm=("mae_mm", "mean"), pass5_case_avg_pct=("pass5", "mean")).reset_index())
    write_csv(frc, "recomputed_registrations_per_class.csv")
    summ = {"counts": cw.outcome.value_counts().to_dict(),
            "deteriorations_by_class": cw[cw.outcome == "deteriorated"].ligament.value_counts().to_dict(),
            "largest_deterioration_mm": float(cw.GCZRL_minus_GCZ_mm.max()),
            "largest_deterioration_case": cw.loc[cw.GCZRL_minus_GCZ_mm.idxmax(), ["case", "ligament"]].tolist(),
            "deteriorations_over_0p5mm": int((cw.GCZRL_minus_GCZ_mm > 0.5).sum())}
    write_json(summ, "primary_case_summary.json")
    log(f"ligaments: {summ['counts']}")


# ------------------------------------------------------------------------------------------ zone counts
def fallback_level(v, lig, thr, min_keep=64):
    """0: calibrated zone (three features); 1: two-feature fallback; 2: y-only fallback (gcz.candidate_vertices)."""
    ff = gcz.threshold_features(gcz.aabb_norm(v, v))
    m = np.ones(len(v), bool)
    for f in gcz.THRESHOLD_FEATURES:
        m &= (ff[f] >= thr[lig][f]["lo"]) & (ff[f] <= thr[lig][f]["hi"])
    if m.sum() >= min_keep:
        return 0, int(m.sum()), int(len(np.unique(v[m], axis=0)))
    m2 = np.ones(len(v), bool)
    for f in ("y_n", "x_half"):
        m2 &= (ff[f] >= thr[lig][f]["lo"]) & (ff[f] <= thr[lig][f]["hi"])
    return (1 if m2.sum() >= min_keep else 2), int(m.sum()), int(len(np.unique(v[m], axis=0)))


def mode_zones():
    """Size of the calibrated zone of every class on every held-out vertebra (VTK and STL file of the same surface) and the
    fallback that gcz.candidate_vertices applies when the zone holds fewer than 64 vertex entries."""
    rows = []
    for subj in COHORT:
        tk = keys_of([s for s in COHORT if s != subj])
        thr = gcz.build_thresholds(cases.train_dict(tk, "vtk"))
        for lv in COHORT[subj]:
            for src in ("vtk", "stl"):
                v = np.asarray(cases.mesh(subj, lv, src), float)
                for lig in LIGAMENTS:
                    lvl, entries, distinct = fallback_level(v, lig, thr)
                    rows.append({"subject": SUBJECT_CODE[subj], "case": case_code(subj, lv), "surface_file": src, "ligament": lig,
                                 "zone_vertex_entries": entries, "zone_distinct_vertices": distinct, "fallback_level": lvl,
                                 "selection_region_entries": len(gcz.candidate_vertices(v, lig, thr)),
                                 "projection_region_entries": len(gcz.candidate_vertices(v, lig, thr, third_fallback=False))})
    df = pd.DataFrame(rows)
    write_csv(df, "zone_counts.csv")
    s = df.groupby(["surface_file", "ligament"]).fallback_level.apply(lambda x: int((x > 0).sum())).unstack()
    log("vertebrae (of 14) whose GCZ selection falls back to a wider region:\n" + s.to_string())


# ------------------------------------------------------------------------------------------ SLD rerun
def mode_sld():
    """Recompute SLD from the meshes (released implementation; needs scripts/fetch_spinelib.py) and compare it with
    the saved SLD output of the primary evaluation. The checkpoint is not overwritten."""
    import pickle
    import sld_official
    saved = pickle.loads((P2 / "checkpoints" / "sld_official_medial.pkl").read_bytes())["pred"]
    pred, secs = {}, {}
    for subj, levels in COHORT.items():
        t0 = time.time()
        out = sld_official.run_subject({lv: read_vtk_polydata(RAW_ROOT / subj / f"{subj}_{lv}.vtk") for lv in levels}, medial=True)
        out.pop("_diag", None)
        for lv in levels:
            pred[(subj, lv)] = out.get(lv, {})
        secs[SUBJECT_CODE[subj]] = round(time.time() - t0)
        log(f"SLD {SUBJECT_CODE[subj]} recomputed in {secs[SUBJECT_CODE[subj]]} s")
    from metrics import to_rows
    to_rows(pred, "SLD").to_csv(OUT / "sld_recomputed_predictions.csv", index=False)
    dev = max_dev(pred, saved)
    df = case_table(pred, "SLD")
    res = {"max_coordinate_deviation_vs_saved_mm": dev, "macro_mae_mm": macro(df), "by_subject": scores(df)["by_subject"],
           "case_classes": int(len(df)), "missing": int(df.missing_prediction.sum()), "seconds": secs}
    write_json(res, "sld_recomputed.json")
    log(f"SLD recomputed: macro {res['macro_mae_mm']:.3f} mm; max deviation from the saved output {dev:.3g} mm")


# ------------------------------------------------------------------------------------- class statistics
def mode_stats():
    """Subject-level paired comparison per class (three held-out subjects; descriptive, no significance claim)."""
    import itertools
    from scipy import stats as st
    P = pd.read_csv(P2 / "outputs" / "per_vertebra_per_ligament_metrics.csv")
    P = P[~P.missing_prediction]
    subj = ["S01", "S02", "S03"]
    per = P.groupby(["method", "subject", "ligament"]).mae_mm.mean()
    rng = np.random.default_rng(0)
    vert = {s: sorted(P[P.subject == s].case.unique()) for s in subj}
    blocks = {c: g for c, g in P.groupby("case")}
    draws = {(o, l): [] for o in ("GCZ", "SLD") for l in LIGAMENTS}
    for _ in range(10000):
        parts = []
        for s in rng.choice(subj, 3, replace=True):
            parts += [blocks[c] for c in rng.choice(vert[s], len(vert[s]), replace=True)]
        m = pd.concat(parts).groupby(["method", "ligament"]).mae_mm.mean()
        for o in ("GCZ", "SLD"):
            for l in LIGAMENTS:
                draws[(o, l)].append(m[("GCZ-RL", l)] - m[(o, l)])
    rows = []
    for o in ("GCZ", "SLD"):
        for l in LIGAMENTS:
            d = np.array([per[("GCZ-RL", s, l)] - per[(o, s, l)] for s in subj])
            sd = float(d.std(ddof=1))
            h = st.t.ppf(0.975, 2) * sd / np.sqrt(3)
            flips = [abs((d * np.array(sg)).mean()) for sg in itertools.product([-1, 1], repeat=3)]
            x = np.array(draws[(o, l)])
            rows.append({"comparison": f"GCZ-RL minus {o}", "ligament": l, "S01_mm": d[0], "S02_mm": d[1], "S03_mm": d[2],
                         "mean_mm": float(d.mean()), "sd_mm": sd, "t95_df2_low_mm": float(d.mean() - h), "t95_df2_high_mm": float(d.mean() + h),
                         "subjects_lower": int((d < -1e-9).sum()), "subjects_equal": int((np.abs(d) <= 1e-9).sum()),
                         "exact_sign_flip_p": float(np.mean([v >= abs(d.mean()) - 1e-12 for v in flips])) if sd > 0 or abs(d.mean()) > 0 else 1.0,
                         "hier_boot_low_mm": float(np.percentile(x, 2.5)), "hier_boot_high_mm": float(np.percentile(x, 97.5)),
                         "pooled_diff_mm": float(P[(P.method == "GCZ-RL") & (P.ligament == l)].mae_mm.mean() - P[(P.method == o) & (P.ligament == l)].mae_mm.mean())})
    df = pd.DataFrame(rows)
    write_csv(df, "class_subject_statistics.csv")
    log("class statistics written")
    print(df.round(3).to_string())


# --------------------------------------------------------------------------------------------- ET seeds
def mode_et_seeds(offsets):
    base = {k: dict(v) for k, v in gczrl.EXTRA_TREES.items()}
    arch = archived_predictions()
    rows = []
    for off in offsets:
        t0 = time.time()
        for k, v in gczrl.EXTRA_TREES.items():
            v["random_state"] = base[k]["random_state"] + off
        pred_rl, sel = {}, {}
        with tempfile.TemporaryDirectory() as tmp:
            run_part2.OUT = Path(tmp)
            (run_part2.OUT / "models").mkdir(parents=True)
            for subj in COHORT:                       # archived registrations (checkpoints are only read)
                _, r, info, _ = run_part2.run_fold(subj, fresh=False)
                pred_rl.update(r)
                sel[info["held_out_subject"]] = {l: [v["extra_trees"], v["alpha"]] for l, v in info["selection"].items()}
        for k, v in gczrl.EXTRA_TREES.items():
            v["random_state"] = base[k]["random_state"]
        from metrics import to_rows
        OUT.mkdir(parents=True, exist_ok=True)
        to_rows(pred_rl, "GCZ-RL").to_csv(OUT / f"et_seed_{off}_predictions.csv.gz", index=False)
        df = case_table(pred_rl, "GCZ-RL")
        sc = scores(df)
        dev = max_dev(pred_rl, arch["GCZ-RL"]) if off == 0 else None
        # independent harness of the extension experiments (not part of the release outputs; checked when present)
        ext = Path(__import__("os").environ.get("GCZRL_EXTENSIONS_OUT", REPO / "extensions" / "outputs")) / f"seed{off}" / "predictions_expert_annotated.csv"
        ext_dev = None
        if ext.exists():
            e = pd.read_csv(ext)
            e = e[e.family == "GCZ-RL"][["patient", "level", "ligament", "point_index", "x", "y", "z"]]
            ext_dev = max_dev(pred_rl, table_from_csv_frame(e))
        df.to_csv(OUT / f"et_seed_{off}_case_class.csv", index=False) if OUT.exists() else None
        rows.append({"offset": off, **{k: v for k, v in sc.items() if not isinstance(v, dict)},
                     **{f"subject_{s}": v for s, v in sc["by_subject"].items()},
                     **{f"class_{c}": v for c, v in sc["by_class"].items()},
                     "max_dev_vs_archived_mm": dev, "max_dev_vs_extension_run_mm": ext_dev,
                     "selection": json.dumps(sel), "seconds": round(time.time() - t0)})
        log(f"ET offset {off}: GCZ-RL {sc['macro_mae_mm']:.3f} mm, dev vs archived {dev}, vs extension run {ext_dev}")
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([rows[-1]]).to_csv(OUT / f"et_seed_{off}.csv", index=False)


def table_from_csv_frame(df):
    """Coordinate frame (patient, level, ligament, point_index, x, y, z) -> {(patient, level): {class: points}}."""
    out = {}
    for (p, lv, lig), grp in df.groupby(["patient", "level", "ligament"], sort=False):
        out.setdefault((str(p), str(lv)), {})[str(lig)] = grp.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
    return out


# ------------------------------------------------------------------------------------------ atlas sweep
def mode_atlas():
    arch = archived_predictions()
    rows, coords, quick = [], [], []
    dev_g = dev_r = 0.0
    for subj in COHORT:
        F = fold(subj)
        log(f"atlas sweep {F['tag']}: thresholds equal to the saved fold model: {F['thresholds_equal_saved']}")
        for key in F["test_keys"]:
            v = cases.mesh(*key, "vtk")
            qr = quick_residuals(F, key, v)
            order = sorted(qr, key=lambda k: (qr[k], F["train_keys"].index(k)))
            for ak in F["train_keys"]:
                g = transfer(F, key, v, ak)
                r = refine(F, key, v, g)
                if ak == F["archived_atlas"][key]:
                    dev_g = max(dev_g, max_dev({key: g}, {key: arch["GCZ"][key]}))
                    dev_r = max(dev_r, max_dev({key: r}, {key: arch["GCZ-RL"][key]}))
                for m, p in (("GCZ", g), ("GCZ-RL", r)):
                    t = case_table({key: p}, m)
                    for _, x in t.iterrows():
                        rows.append({"subject": SUBJECT_CODE[subj], "case": case_code(*key), "atlas": case_code(*ak),
                                     "same_level": ak[1] == key[1], "quick_residual_mm": qr[ak], "quick_rank": order.index(ak) + 1,
                                     "archived_atlas": ak == F["archived_atlas"][key], "method": m, "ligament": x.ligament,
                                     "mae_mm": x.mae_mm, "pass5": x.pass5, "n_matched": x.n_matched})
                    for lig, pts in p.items():
                        for i, (px, py, pz) in enumerate(np.atleast_2d(pts)):
                            coords.append({"case": case_code(*key), "atlas": case_code(*ak), "method": m, "ligament": lig,
                                           "point_index": i, "x": px, "y": py, "z": pz})
            log(f"  {case_code(*key)}: {len(F['train_keys'])} atlases; quick-ICP choice here {case_code(*order[0])}, archived {case_code(*F['archived_atlas'][key])}")
    df = pd.DataFrame(rows)
    write_csv(df, "atlas_sweep_case_class.csv")
    pd.DataFrame(coords).to_csv(OUT / "atlas_sweep_predictions.csv.gz", index=False)
    write_json({"max_dev_archived_atlas_GCZ_mm": dev_g, "max_dev_archived_atlas_GCZRL_mm": dev_r}, "atlas_sweep_check.json")
    log(f"atlas sweep: {df.groupby(['case', 'atlas']).ngroups} target-atlas pairs; archived-atlas entries deviate from the "
        f"archived predictions by at most {dev_g:.2e} mm (GCZ) and {dev_r:.2e} mm (GCZ-RL)")


# ---------------------------------------------------------------------------------- fixed-atlas ICP seeds
def mode_icp_seeds(offsets):
    arch = archived_predictions()
    for off in offsets:
        t0 = time.time()
        pg, pr = {}, {}
        for subj in COHORT:
            F = fold(subj)
            for key in F["test_keys"]:
                v = cases.mesh(*key, "vtk")
                pg[key] = transfer(F, key, v, F["archived_atlas"][key], full_seed_shift=off * SEED_STEP)
                pr[key] = refine(F, key, v, pg[key])
        tg, tr = case_table(pg, "GCZ"), case_table(pr, "GCZ-RL")
        pd.concat([tg, tr]).to_csv(OUT / f"icp_seed_fixed_atlas_{off}_case_class.csv", index=False)
        sg, sr = scores(tg), scores(tr)
        row = {"offset": off, "GCZ_mm": sg["macro_mae_mm"], "GCZRL_mm": sr["macro_mae_mm"],
               "GCZ_pass5": sg["pass5_case_avg_pct"], "GCZRL_pass5": sr["pass5_case_avg_pct"],
               **{f"GCZ_{s}": x for s, x in sg["by_subject"].items()}, **{f"GCZRL_{s}": x for s, x in sr["by_subject"].items()},
               "max_dev_GCZ_vs_archived_mm": max_dev(pg, arch["GCZ"]), "max_dev_GCZRL_vs_archived_mm": max_dev(pr, arch["GCZ-RL"]),
               "seconds": round(time.time() - t0)}
        pd.DataFrame([row]).to_csv(OUT / f"icp_seed_fixed_atlas_{off}.csv", index=False)
        log(f"fixed-atlas ICP offset {off}: GCZ {row['GCZ_mm']:.3f}, GCZ-RL {row['GCZRL_mm']:.3f}, "
            f"max deviation from archived GCZ {row['max_dev_GCZ_vs_archived_mm']:.3g} mm")


# ------------------------------------------------------------------------------------------------- mesh
def taubin(v, faces, iters, lam=0.5, mu=-0.53):
    n = len(v)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    W = sp.diags(1.0 / deg) @ A
    x = v.copy()
    for _ in range(iters):
        x = x + lam * (W @ x - x)
        x = x + mu * (W @ x - x)
    return x


MESH_CONFIGS = [  # name, kind, parameter, repetitions (predefined before any run)
    ("STL surface file", "stl", None, 1),
    ("Vertex subsampling 50%", "subsample", 0.50, 3),
    ("Vertex subsampling 25%", "subsample", 0.25, 3),
    ("Gaussian vertex noise 0.25 mm", "noise", 0.25, 3),
    ("Gaussian vertex noise 0.5 mm", "noise", 0.50, 3),
    ("Taubin smoothing, 10 iterations", "taubin", 10, 1),
    ("Taubin smoothing, 30 iterations", "taubin", 30, 1),
]


def perturbed(key, kind, par, rep, fold_index, case_index):
    v = cases.mesh(*key, "vtk")
    rng = np.random.default_rng([rep, fold_index, case_index, 7])
    if kind == "stl":
        return np.asarray(cases.mesh(*key, "stl"), float)
    if kind == "subsample":
        idx = np.sort(rng.choice(len(v), int(round(par * len(v))), replace=False))
        return v[idx].copy()
    if kind == "noise":
        return v + rng.normal(0.0, par, v.shape)
    if kind == "taubin":
        vv, faces = read_vtk_polydata(RAW_ROOT / key[0] / f"{key[0]}_{key[1]}.vtk")
        assert np.allclose(vv, v)
        return taubin(v, faces, int(par))
    raise ValueError(kind)


def mode_mesh():
    rows = []
    for name, kind, par, reps in MESH_CONFIGS:
        for rep in range(reps):
            t0 = time.time()
            for fi, subj in enumerate(COHORT):
                F = fold(subj)
                for ci, key in enumerate(F["test_keys"]):
                    v = perturbed(key, kind, par, rep, fi, ci)
                    v0 = cases.mesh(*key, "vtk")
                    shift = float(cKDTree(v0).query(v)[0].mean())
                    qr = quick_residuals(F, key, v)
                    chosen = min(F["train_keys"], key=lambda k: (qr[k], F["train_keys"].index(k)))
                    done = {}
                    for atlas_rule, ak in (("archived atlas", F["archived_atlas"][key]), ("atlas selected again", chosen)):
                        if ak not in done:
                            g = transfer(F, key, v, ak)
                            done[ak] = (g, refine(F, key, v, g))
                        g, r = done[ak]
                        for m, p in (("GCZ", g), ("GCZ-RL", r)):
                            t = case_table({key: p}, m)
                            for _, x in t.iterrows():
                                rows.append({"configuration": name, "kind": kind, "parameter": par, "repetition": rep,
                                             "atlas_rule": atlas_rule, "subject": SUBJECT_CODE[subj], "case": case_code(*key),
                                             "atlas": case_code(*ak), "atlas_changed": ak != F["archived_atlas"][key],
                                             "vertices": len(v), "mean_vertex_shift_mm": shift, "method": m,
                                             "ligament": x.ligament, "mae_mm": x.mae_mm, "pass5": x.pass5,
                                             "missing_prediction": bool(x.missing_prediction)})
            log(f"mesh {name} rep {rep}: {round(time.time() - t0)} s")
            pd.DataFrame(rows).to_csv(OUT / "mesh_sensitivity_case_class.csv", index=False)
    write_csv(pd.DataFrame(rows), "mesh_sensitivity_case_class.csv")


def mode_mesh_pose():
    """Pose of the full ICP (archived atlas, seed of the method) on every perturbed mesh of mode_mesh, compared with the pose on
    the unperturbed mesh: rotation angle, translation, mean displacement of the transformed atlas, and the ICP residual. Uses no
    annotation, so it shows registration failures independently of the reference errors."""
    rows = []
    base = {}
    for name, kind, par, reps in MESH_CONFIGS:
        for rep in range(reps):
            t0 = time.time()
            for fi, subj in enumerate(COHORT):
                F = fold(subj)
                for ci, key in enumerate(F["test_keys"]):
                    ak = F["archived_atlas"][key]
                    av = F["atlas"][ak]["verts"]
                    s = 1000 + index_of(F, key)
                    if key not in base:
                        v0 = np.asarray(cases.mesh(*key, "vtk"), float)
                        base[key] = gcz.icp(av, v0, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s) + (cKDTree(v0),)
                    r0, t0_, kd0 = base[key]
                    v = perturbed(key, kind, par, rep, fi, ci)
                    r, t = gcz.icp(av, v, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s)
                    ang = float(np.degrees(np.arccos(np.clip((np.trace(r0.T @ r) - 1) / 2, -1, 1))))
                    disp = float(np.linalg.norm(gcz.apply(r0, t0_, av) - gcz.apply(r, t, av), axis=1).mean())
                    res = float(kd0.query(gcz.apply(r, t, av))[0].mean())          # residual against the unperturbed surface
                    rows.append({"configuration": name, "repetition": rep, "subject": SUBJECT_CODE[subj], "case": case_code(*key),
                                 "rotation_change_deg": ang, "translation_change_mm": float(np.linalg.norm(t - t0_)),
                                 "mean_atlas_displacement_mm": disp, "residual_to_original_surface_mm": res,
                                 "residual_unperturbed_mm": float(kd0.query(gcz.apply(r0, t0_, av))[0].mean())})
            log(f"pose {name} rep {rep}: {round(time.time() - t0)} s")
    df = pd.DataFrame(rows)
    df["registration_changed"] = df.mean_atlas_displacement_mm > 2.0
    write_csv(df, "mesh_registration_pose.csv")
    log("vertebra-runs whose registration moved the atlas by more than 2 mm on average:\n"
        + df.groupby("configuration").registration_changed.agg(["sum", "size"]).to_string())


# ---------------------------------------------------------------------------------------------- summary
def run_summary(label, kind, g_vals, r_vals, subj_pairs, notes, sld=SLD_MACRO):
    g, r = np.asarray(g_vals, float), np.asarray(r_vals, float)
    red = (g - r) / g * 100
    return {"family": label, "artifacts": kind, "runs": int(len(r)),
            "GCZ_mean": float(g.mean()), "GCZ_sd": float(g.std(ddof=1)) if len(g) > 1 else 0.0, "GCZ_min": float(g.min()), "GCZ_max": float(g.max()),
            "GCZRL_mean": float(r.mean()), "GCZRL_sd": float(r.std(ddof=1)) if len(r) > 1 else 0.0, "GCZRL_min": float(r.min()), "GCZRL_max": float(r.max()),
            "reduction_min_pct": float(red.min()), "reduction_max_pct": float(red.max()),
            "runs_GCZRL_below_GCZ": int((r < g).sum()), "subject_runs_GCZRL_below_GCZ": int(sum(1 for a, b in subj_pairs if b < a)),
            "subject_runs": int(len(subj_pairs)), "runs_GCZRL_below_SLD": int((r < sld).sum()), "notes": notes}


def mode_summary():
    fam = []
    # 1 Extra Trees seeds
    et = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("et_seed_[0-9]*.csv")) if "case_class" not in p.name]).sort_values("offset")
    e0 = pd.read_csv(OUT / "et_seed_0_case_class.csv")
    chg, nchg = [], []
    for off in et.offset:
        ck = pd.read_csv(OUT / f"et_seed_{int(off)}_case_class.csv").merge(e0, on=["case", "ligament"], suffixes=("", "_0"))
        d = (ck.mae_mm - ck.mae_mm_0).abs()
        chg.append(float(d.max()))
        nchg.append(int((d > 1e-9).sum()))
    et["max_case_class_change_mm"], et["changed_case_classes_of_98"] = chg, nchg
    write_csv(et, "et_seeds.csv")
    gcz_ref = scores(case_table(archived_predictions()["GCZ"], "GCZ"))
    pairs = [(gcz_ref["by_subject"][s], r[f"subject_{s}"]) for _, r in et.iterrows() for s in ("S01", "S02", "S03")]
    fam.append(run_summary("Extra Trees random states (10 offsets)", "archived registrations; inner selection, training and prediction repeated",
                           [gcz_ref["macro_mae_mm"]] * len(et), et.macro_mae_mm, pairs, "GCZ does not depend on these seeds"))
    # 2 complete recomputation (reused)
    ic = pd.read_csv(REPO / "paper" / "outputs" / "icp_seed_sensitivity" / "summary.csv")
    subj = {int(json.loads(p.read_text())["offset"]): json.loads(p.read_text()) for p in (REPO / "paper" / "outputs" / "icp_seed_sensitivity").glob("offset_*.json")}
    pairs = [(subj[o]["GCZ"]["by_subject"][s], subj[o]["GCZ-RL"]["by_subject"][s]) for o in subj for s in ("S01", "S02", "S03")]
    fam.append(run_summary("Complete recomputation of the registrations (10 ICP seed offsets)", "complete recomputation; models retrained",
                           ic.GCZ_mm, ic.GCZRL_mm, pairs, "reused from the verified runs of 27 and 29 October 2026"))
    # 3 full-ICP seeds with archived atlas
    fx = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("icp_seed_fixed_atlas_[0-9]*.csv")) if "case_class" not in p.name]).sort_values("offset")
    # change of the vertebra-class errors against offset 0 (the point sets are farthest-point samples of the snapped candidates,
    # so a point-wise deviation between two runs is not a meaningful measure of change)
    c0 = pd.read_csv(OUT / "icp_seed_fixed_atlas_0_case_class.csv")
    chg, nchg = [], []
    for off in fx.offset:
        ck = pd.read_csv(OUT / f"icp_seed_fixed_atlas_{int(off)}_case_class.csv").merge(c0, on=["method", "case", "ligament"], suffixes=("", "_0"))
        d = (ck.mae_mm - ck.mae_mm_0).abs()
        chg.append(float(d.max()))
        nchg.append(int((d > 1e-9).sum()))
    fx["max_case_class_change_mm"], fx["changed_case_classes_of_196"] = chg, nchg
    write_csv(fx, "icp_seeds_fixed_atlas.csv")
    pairs = [(r[f"GCZ_{s}"], r[f"GCZRL_{s}"]) for _, r in fx.iterrows() for s in ("S01", "S02", "S03")]
    fam.append(run_summary("Full-ICP seed with the archived atlas (10 offsets)", "test-time recomputation; frozen fold models",
                           fx.GCZ_mm, fx.GCZRL_mm, pairs, "isolates the full registration from the atlas selection"))
    # 4 atlas sweep
    a = pd.read_csv(OUT / "atlas_sweep_case_class.csv")
    vt = a.groupby(["subject", "case", "atlas", "method", "same_level", "quick_rank", "archived_atlas"]).mae_mm.mean().reset_index()
    w = vt.pivot_table(index=["subject", "case", "atlas", "same_level", "quick_rank", "archived_atlas"], columns="method", values="mae_mm").reset_index()
    w["diff"] = w["GCZ-RL"] - w["GCZ"]
    write_csv(w, "atlas_sweep_vertebra.csv")
    per_case = w.groupby(["subject", "case"]).agg(atlases=("atlas", "size"), GCZ_mean=("GCZ", "mean"), GCZ_sd=("GCZ", "std"),
                                                    GCZ_min=("GCZ", "min"), GCZ_max=("GCZ", "max"), GCZRL_mean=("GCZ-RL", "mean"),
                                                    GCZRL_sd=("GCZ-RL", "std"), GCZRL_min=("GCZ-RL", "min"), GCZRL_max=("GCZ-RL", "max"),
                                                    pairs_GCZRL_lower=("diff", lambda d: int((d < -1e-9).sum()))).reset_index()
    write_csv(per_case, "atlas_sweep_per_vertebra.csv")
    rng = np.random.default_rng(0)
    cases_ = sorted(w.case.unique())
    G = [w[w.case == c]["GCZ"].to_numpy() for c in cases_]
    R = [w[w.case == c]["GCZ-RL"].to_numpy() for c in cases_]
    S = [w[w.case == c].subject.iloc[0] for c in cases_]
    draws_g, draws_r, subj_pairs = [], [], []
    for _ in range(10000):
        idx = [rng.integers(len(x)) for x in G]
        gg = np.array([G[i][j] for i, j in enumerate(idx)])
        rr = np.array([R[i][j] for i, j in enumerate(idx)])
        draws_g.append(gg.mean())
        draws_r.append(rr.mean())
        for s in ("S01", "S02", "S03"):
            m = np.array([x == s for x in S])
            subj_pairs.append((gg[m].mean(), rr[m].mean()))
    write_csv(pd.DataFrame({"GCZ_mm": draws_g, "GCZRL_mm": draws_r}), "atlas_sweep_random_assignment_draws.csv")
    fam.append(run_summary("Atlas drawn at random from all admissible atlases (10 000 draws)", "test-time recomputation; frozen fold models",
                           draws_g, draws_r, subj_pairs, "every training vertebra as atlas; uniform draw per held-out vertebra"))
    same = w[w.same_level].groupby("case")[["GCZ", "GCZ-RL"]].mean()
    oracle_g = w.groupby("case").GCZ.min().mean()
    worst_g = w.groupby("case").GCZ.max().mean()
    atlas_extra = {"pairs": int(len(w)), "pairs_GCZRL_lower": int((w["diff"] < -1e-9).sum()), "pairs_equal": int((w["diff"].abs() <= 1e-9).sum()),
                   "expected_GCZ_mm": float(np.mean([x.mean() for x in G])), "expected_GCZRL_mm": float(np.mean([x.mean() for x in R])),
                   "draw_GCZRL_p2_5": float(np.percentile(draws_r, 2.5)), "draw_GCZRL_p97_5": float(np.percentile(draws_r, 97.5)),
                   "draw_GCZ_p2_5": float(np.percentile(draws_g, 2.5)), "draw_GCZ_p97_5": float(np.percentile(draws_g, 97.5)),
                   "same_level_rule_GCZ_mm": float(same.GCZ.mean()), "same_level_rule_GCZRL_mm": float(same["GCZ-RL"].mean()),
                   "same_level_cases": int(len(same)),
                   "archived_GCZ_mm": float(w[w.archived_atlas].GCZ.mean()), "archived_GCZRL_mm": float(w[w.archived_atlas]["GCZ-RL"].mean()),
                   "quick_rank1_here_GCZ_mm": float(w[w.quick_rank == 1].GCZ.mean()), "quick_rank1_here_GCZRL_mm": float(w[w.quick_rank == 1]["GCZ-RL"].mean()),
                   "quick_rank2_GCZ_mm": float(w[w.quick_rank == 2].GCZ.mean()), "quick_rank2_GCZRL_mm": float(w[w.quick_rank == 2]["GCZ-RL"].mean()),
                   "lowest_attainable_GCZ_mm": float(oracle_g), "highest_GCZ_mm": float(worst_g),
                   "lowest_attainable_GCZRL_mm": float(w.groupby("case")["GCZ-RL"].min().mean()), "highest_GCZRL_mm": float(w.groupby("case")["GCZ-RL"].max().mean()),
                   "GCZRL_at_GCZ_best_atlas_mm": float(w.loc[w.groupby("case").GCZ.idxmin(), "GCZ-RL"].mean()),
                   "spearman_quick_residual_vs_GCZ": float(pd.Series(w.quick_rank).corr(pd.Series(w.GCZ), method="spearman")),
                   "quick_rank1_changed_vs_archived": sorted(w[(w.quick_rank == 1) & ~w.archived_atlas].case.tolist()),
                   "largest_increase_mm": float(w["diff"].max()),
                   "largest_increase_pair": w.loc[w["diff"].idxmax(), ["case", "atlas"]].tolist(),
                   "mean_within_vertebra_sd_GCZ_mm": float(w.groupby("case").GCZ.std().mean()),
                   "mean_within_vertebra_sd_GCZRL_mm": float(w.groupby("case")["GCZ-RL"].std().mean()),
                   "draws_GCZRL_below_GCZ": int((np.array(draws_r) < np.array(draws_g)).sum()),
                   "draws_GCZRL_below_SLD": int((np.array(draws_r) < SLD_MACRO).sum())}
    cc = a.pivot_table(index=["case", "atlas", "ligament"], columns="method", values="mae_mm").reset_index()
    cc["d"] = cc["GCZ-RL"] - cc["GCZ"]
    atlas_extra["class_share_pairs_lower_pct"] = {l: float((g.d < -1e-9).mean() * 100) for l, g in cc.groupby("ligament")}
    atlas_extra["class_share_pairs_higher_pct"] = {l: float((g.d > 1e-9).mean() * 100) for l, g in cc.groupby("ligament")}
    write_json(atlas_extra, "atlas_sweep_summary.json")
    # 5 projection (reused ablation)
    ab = pd.read_csv(REPO / "paper" / "outputs" / "revision" / "table_ablation_components.csv")
    apc = pd.read_csv(REPO / "paper" / "outputs" / "revision" / "ablation_per_case.csv")
    proj = (apc[~apc.missing_prediction].groupby(["method", "subject", "ligament"]).mae_mm.mean()
            .groupby(["method", "subject"]).mean().unstack())
    write_csv(proj.reset_index(), "projection_ablation_by_subject.csv")
    # 6 mesh
    me = pd.read_csv(OUT / "mesh_sensitivity_case_class.csv")
    rows = []
    for (cfg, rule), mm in me.groupby(["configuration", "atlas_rule"]):
        runs = []
        for rep, x in mm.groupby("repetition"):
            sg, sr = macro(x[x.method == "GCZ"]), macro(x[x.method == "GCZ-RL"])
            sp = [(macro(x[(x.method == "GCZ") & (x.subject == s)]), macro(x[(x.method == "GCZ-RL") & (x.subject == s)])) for s in ("S01", "S02", "S03")]
            runs.append((sg, sr, sp, int(x[x.method == "GCZ"].drop_duplicates("case").atlas_changed.sum()),
                         float(x.drop_duplicates("case").mean_vertex_shift_mm.mean())))
        rows.append({"configuration": cfg, "atlas_rule": rule, "repetitions": len(runs),
                     "GCZ_mean": float(np.mean([r[0] for r in runs])), "GCZ_min": float(np.min([r[0] for r in runs])), "GCZ_max": float(np.max([r[0] for r in runs])),
                     "GCZRL_mean": float(np.mean([r[1] for r in runs])), "GCZRL_min": float(np.min([r[1] for r in runs])), "GCZRL_max": float(np.max([r[1] for r in runs])),
                     "GCZRL_sd": float(np.std([r[1] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                     "runs_GCZRL_below_GCZ": int(sum(r[1] < r[0] for r in runs)),
                     "subject_runs_GCZRL_below_GCZ": int(sum(b < a for r in runs for a, b in r[2])), "subject_runs": 3 * len(runs),
                     "atlas_changed_mean": float(np.mean([r[3] for r in runs])), "mean_vertex_shift_mm": float(np.mean([r[4] for r in runs])),
                     "missing_case_classes": int(mm.missing_prediction.sum())})
    mesh = pd.DataFrame(rows)
    order = {c[0]: i for i, c in enumerate(MESH_CONFIGS)}
    mesh = mesh.sort_values(["atlas_rule", "configuration"], key=lambda s: s.map(order) if s.name == "configuration" else s).reset_index(drop=True)
    write_csv(mesh, "mesh_sensitivity_summary.csv")
    for rule in ("archived atlas", "atlas selected again"):
        mm = me[me.atlas_rule == rule]
        rr = [(macro(x[x.method == "GCZ"]), macro(x[x.method == "GCZ-RL"])) for _, x in mm.groupby(["configuration", "repetition"])]
        sp = [(macro(x[(x.method == "GCZ") & (x.subject == s)]), macro(x[(x.method == "GCZ-RL") & (x.subject == s)]))
              for _, x in mm.groupby(["configuration", "repetition"]) for s in ("S01", "S02", "S03")]
        fam.append(run_summary(f"Mesh perturbations of the held-out vertebra, {rule} (15 runs)", "test-time recomputation; frozen fold models",
                               [a for a, _ in rr], [b for _, b in rr], sp, "7 predefined configurations, 15 runs"))
    fam = pd.DataFrame(fam)
    write_csv(fam, "sensitivity_summary.csv")
    write_json({"families": fam.to_dict("records"), "atlas_sweep": atlas_extra,
                "projection_ablation": ab.to_dict("records"),
                "projection_ablation_by_subject": {m: proj.loc[m].to_dict() for m in proj.index}}, "sensitivity_summary.json")
    log("summary written")
    print(fam[["family", "runs", "GCZ_mean", "GCZRL_mean", "GCZRL_sd", "GCZRL_min", "GCZRL_max", "runs_GCZRL_below_GCZ",
               "subject_runs_GCZRL_below_GCZ", "subject_runs", "runs_GCZRL_below_SLD"]].to_string())



# ------------------------------------------------------------------------------------------ comparison with the extension run
def mode_et_extension():
    """Fill max_dev_vs_extension_run_mm of et_seed_<k>.csv from the saved predictions, once the extension experiments have run
    (REPRODUCE_PAPER.ps1 runs the validation round before them); nothing is recomputed."""
    base = Path(__import__("os").environ.get("GCZRL_EXTENSIONS_OUT", REPO / "extensions" / "outputs"))
    for f in sorted(OUT.glob("et_seed_[0-9]*.csv")):
        if "case_class" in f.name:
            continue
        off = int(f.stem.split("_")[-1])
        ext = base / f"seed{off}" / "predictions_expert_annotated.csv"
        if not ext.exists():
            continue
        e = pd.read_csv(ext)
        e = e[e.family == "GCZ-RL"][["patient", "level", "ligament", "point_index", "x", "y", "z"]]
        mine = pd.read_csv(OUT / f"et_seed_{off}_predictions.csv.gz")
        dev = max_dev(table_from_csv_frame(mine), table_from_csv_frame(e))
        t = pd.read_csv(f)
        t["max_dev_vs_extension_run_mm"] = dev
        t.to_csv(f, index=False)
        print(f"offset {off}: largest deviation from the extension run {dev:.3g} mm")

if __name__ == "__main__":
    mode, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    OUT.mkdir(parents=True, exist_ok=True)
    {"audit": lambda: mode_audit(), "ligaments": lambda: mode_ligaments(), "stats": lambda: mode_stats(), "sld": lambda: mode_sld(), "zones": lambda: mode_zones(), "mesh_pose": lambda: mode_mesh_pose(),
     "et_seeds": lambda: mode_et_seeds(args), "et_extension": lambda: mode_et_extension(),
     "atlas": lambda: mode_atlas(), "icp_seeds": lambda: mode_icp_seeds(args), "mesh": lambda: mode_mesh(),
     "summary": lambda: mode_summary()}[mode]()
