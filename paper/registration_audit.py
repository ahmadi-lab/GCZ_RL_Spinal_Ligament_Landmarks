"""Registration audit of the primary evaluation: where the archived and the recomputed ICP registrations differ, and why.

The GCZ geometry of the primary evaluation (atlas selection by quick ICP, full ICP, transfer, snapping) is stored in
part2_patient_loso_14/checkpoints (the "archived registrations"). Recomputing it (run_part2.py --fresh) selects a
different atlas for some vertebrae. This script replicates run_part2.gcz_predict and gcz.predict_case step by step, with
the same seeds and the same order of atlas candidates, and records every intermediate result.

Modes
  log       every registration of every fold (14 held-out targets and the training-side registrations that produce the
            residual targets): all quick-ICP residuals, the chosen atlas, the archived choice, the full-ICP transform (R, t),
            its residual, and whether the GCZ points equal the archived ones; when the choice differs from the archived one,
            the archived atlas is also forced, to test whether full ICP, transfer, and snapping reproduce the archived points
  ties      quick-ICP residuals of every atlas candidate of the 14 held-out targets for the ten seed offsets of
            icp_seed_sensitivity.py: how close the competing atlases are relative to the seed-to-seed variability
  perturb   the same atlas selection after perturbing the target coordinates by +-1e-9 and +-1e-6 mm (three noise seeds):
            sensitivity of the selection and of the final transform to floating-point-sized differences
  repeat    two complete recomputations of the primary evaluation (icp_seed_sensitivity.run(0)) into separate folders and
            their comparison with each other and with the stored run of 27 October 2026
  env       the software environment (Python, OS, packages, BLAS) as a machine-readable lock record
Outputs: paper/outputs/registration_audit/ (JSON, CSV, NPZ with SHA-256 in registration_manifest.json).
Usage: python paper/registration_audit.py log ties perturb env    |    python paper/registration_audit.py repeat
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
P2 = REPO / "part2_patient_loso_14"
OUT = REPO / "paper" / "outputs" / "registration_audit"
sys.path.insert(0, str(REPO / "code" / "ligament"))
sys.path.insert(0, str(P2))
sys.path.insert(0, str(REPO / "paper"))
import cases  # noqa: E402
import gcz  # noqa: E402
import run_part2  # noqa: E402
from data_io import SUBJECT_CODE  # noqa: E402

SURFACE = run_part2.SURFACE
SEED_STEP = 10_000


def code(k):
    return f"{SUBJECT_CODE[k[0]]}_{k[1]}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def archived():
    """Archived choices and GCZ points of every registration (checkpoints)."""
    import pickle
    choice, points = {}, {}
    for subj in run_part2.COHORT:
        g = pickle.loads((P2 / "checkpoints" / f"fold_held_{SUBJECT_CODE[subj]}_gcz.pkl").read_bytes())
        for role in ("test", "train"):
            for k, v in g[f"{role}_atlas"].items():
                choice[(SUBJECT_CODE[subj], role, code(k))] = v.split(" ")[0]
            for k, v in g[f"{role}_gcz"].items():
                points[(SUBJECT_CODE[subj], role, code(k))] = v
    return choice, points


def max_diff(a, b):
    d = 0.0
    for lig in set(a) | set(b):
        x, y = a.get(lig), b.get(lig)
        if x is None or y is None or np.shape(x) != np.shape(y):
            return float("inf")
        d = max(d, float(np.abs(np.asarray(x) - np.asarray(y)).max())) if np.size(x) else d
    return d


def select(v, atlas, quick_seeds, sample_seed):
    """gcz.select_atlas with every residual recorded (identical arithmetic and random streams)."""
    kd = cKDTree(v)
    rng = np.random.default_rng(sample_seed)
    rows, best_res, best_key = [], float("inf"), None
    for (key, d), seed in zip(atlas.items(), quick_seeds):
        av = d["verts"]
        rq, tq = gcz.icp(av, v, n_sub=1200, max_iter=40, tol=1e-5, seed=seed)
        idx = rng.choice(len(av), min(1200, len(av)), replace=False)
        res = float(kd.query(gcz.apply(rq, tq, av[idx]))[0].mean())
        rows.append({"atlas": code(key), "quick_seed": seed, "quick_residual_mm": res})
        if res < best_res:
            best_res, best_key = res, key
    return best_key, best_res, rows


def registrations(targets, atlas_keys, zone_keys, seed0, fold, role, forced=None, perturb=None, quick_only=False):
    """run_part2.gcz_predict with logging; forced: {target code: atlas code} replaces the selection."""
    zone_data = cases.train_dict(zone_keys, SURFACE)
    thr = gcz.build_thresholds(zone_data)
    ref = next((k for k in zone_keys if k[1] == "L3"), zone_keys[0])
    fb = gcz.build_fallback_template(zone_data, ref, dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
    atlas = {k: {"verts": cases.mesh(*k, SURFACE), "gt": cases.landmarks(*k)} for k in atlas_keys}
    out = []
    for i, key in enumerate(targets):
        s = seed0 + i
        v = cases.mesh(*key, SURFACE)
        if perturb is not None:
            eps, pseed = perturb
            v = v + np.random.default_rng(pseed * 1000 + i).uniform(-eps, eps, v.shape)
        best, best_res, rows = select(v, atlas, [300 + s + j for j in range(len(atlas))], 400 + s)
        if forced and code(key) in forced:
            best = next(k for k in atlas if code(k) == forced[code(key)])
        if quick_only:
            out.append({"fold": fold, "role": role, "target": code(key), "candidates": rows, "chosen_atlas": code(best), "quick_residual_mm": best_res})
            continue
        av = atlas[best]["verts"]
        r, t = gcz.icp(av, v, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s)
        pred = gcz.predict_from_alignment(v, r, t, av, atlas[best].get("gt") or {}, thr, fb, third_fallback=True)
        full_res = float(cKDTree(v).query(gcz.apply(r, t, av))[0].mean())
        out.append({"fold": fold, "role": role, "target": code(key), "seed0": seed0, "index": i, "candidates": rows,
                    "chosen_atlas": code(best), "quick_residual_mm": best_res, "full_seed": 200 + s, "R": r.tolist(), "t": t.tolist(),
                    "full_icp_mean_nn_mm": full_res, "pred": pred})
    return out


def all_registrations(offset=0, forced=None, perturb=None, roles=("test", "train"), quick_only=False):
    out = []
    for subj in run_part2.COHORT:
        fold = SUBJECT_CODE[subj]
        train_subjects = [x for x in run_part2.COHORT if x != subj]
        train_keys, test_keys = run_part2.keys_of(train_subjects), run_part2.keys_of([subj])
        if "test" in roles:
            out += registrations(test_keys, train_keys, train_keys, 1000 + offset * SEED_STEP, fold, "test",
                                 (forced or {}).get((fold, "test")), perturb, quick_only)
        if "train" in roles:
            n_done = 0
            for s in train_subjects:
                other = [k for k in train_keys if k[0] != s]
                out += registrations(run_part2.keys_of([s]), other, other, 2000 + 100 * n_done + offset * SEED_STEP, fold, "train",
                                     (forced or {}).get((fold, "train")), perturb, quick_only)
                n_done += len(run_part2.keys_of([s]))
    return out


def mode_log():
    t0 = time.time()
    choice, points = archived()
    regs = all_registrations()
    rows, forced = [], {}
    for r in regs:
        key = (r["fold"], r["role"], r["target"])
        r["archived_atlas"] = choice[key]
        r["gcz_points_max_diff_to_archived_mm"] = max_diff(r["pred"], points[key])
        if r["chosen_atlas"] != r["archived_atlas"]:
            forced.setdefault((r["fold"], r["role"]), {})[r["target"]] = r["archived_atlas"]
    # force the archived atlas where the selection differs: do full ICP, transfer, and snapping reproduce the archived points?
    forced_regs = {(r["fold"], r["role"], r["target"]): r for r in all_registrations(forced=forced)} if forced else {}
    tr = {}
    for r in regs:
        key = (r["fold"], r["role"], r["target"])
        cand = {c["atlas"]: c["quick_residual_mm"] for c in r["candidates"]}
        f = forced_regs.get(key)
        rows.append({"fold": r["fold"], "role": r["role"], "target": r["target"], "n_candidates": len(r["candidates"]),
                     "chosen_atlas_recomputed": r["chosen_atlas"], "archived_atlas": r["archived_atlas"],
                     "same_atlas": r["chosen_atlas"] == r["archived_atlas"],
                     "quick_residual_chosen_mm": r["quick_residual_mm"], "quick_residual_archived_atlas_mm": cand[r["archived_atlas"]],
                     "gap_to_second_best_mm": sorted(cand.values())[1] - sorted(cand.values())[0] if len(cand) > 1 else np.nan,
                     "full_icp_mean_nn_mm": r["full_icp_mean_nn_mm"],
                     "gcz_points_max_diff_to_archived_mm": r["gcz_points_max_diff_to_archived_mm"],
                     "forced_archived_atlas_max_diff_mm": (max_diff(f["pred"], points[key]) if f and r["chosen_atlas"] != r["archived_atlas"] else np.nan)})
        tr[f"{r['fold']}|{r['role']}|{r['target']}|R"] = np.array(r["R"])
        tr[f"{r['fold']}|{r['role']}|{r['target']}|t"] = np.array(r["t"])
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "registration_log.csv", index=False)
    log = [{k: v for k, v in r.items() if k != "pred"} for r in regs]
    (OUT / "registration_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    np.savez(OUT / "transforms_recomputed_offset0.npz", **tr)
    summ = {"registrations": len(df), "held_out": int((df.role == "test").sum()), "training_side": int((df.role == "train").sum()),
            "same_atlas": int(df.same_atlas.sum()), "different_atlas": df[~df.same_atlas][["fold", "role", "target", "archived_atlas", "chosen_atlas_recomputed",
                                                                                         "quick_residual_archived_atlas_mm", "quick_residual_chosen_mm"]].to_dict("records"),
            "same_atlas_points_identical": int(((df.gcz_points_max_diff_to_archived_mm < 1e-9) & df.same_atlas).sum()),
            "same_atlas_max_point_diff_mm": float(df[df.same_atlas].gcz_points_max_diff_to_archived_mm.max()),
            "forced_archived_atlas_points_identical": int((df.forced_archived_atlas_max_diff_mm < 1e-9).sum()),
            "forced_archived_atlas_max_point_diff_mm": float(df.forced_archived_atlas_max_diff_mm.max()) if df.forced_archived_atlas_max_diff_mm.notna().any() else None,
            "seconds": round(time.time() - t0)}
    (OUT / "registration_log_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


def mode_ties(offsets=range(10)):
    rows = []
    for k in offsets:
        for r in all_registrations(offset=k, roles=("test",), quick_only=True):
            for c in r["candidates"]:
                rows.append({"offset": k, "fold": r["fold"], "target": r["target"], "atlas": c["atlas"], "quick_residual_mm": c["quick_residual_mm"],
                             "chosen": c["atlas"] == r["chosen_atlas"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "atlas_ties_by_offset.csv", index=False)
    choice, _ = archived()
    summ = []
    for (fold, tgt), g in df.groupby(["fold", "target"]):
        st = g.groupby("atlas").quick_residual_mm.agg(["mean", "std", "min", "max"])
        freq = g[g.chosen].atlas.value_counts()
        arch = choice[(fold, "test", tgt)]
        best2 = st["mean"].nsmallest(2)
        summ.append({"fold": fold, "target": tgt, "archived_atlas": arch, "most_often_chosen": freq.idxmax(), "times_chosen_most": int(freq.max()),
                     "distinct_atlases_chosen": int(freq.size), "archived_atlas_chosen_in_offsets": int(freq.get(arch, 0)),
                     "best_mean_residual_mm": float(best2.iloc[0]), "second_mean_residual_mm": float(best2.iloc[1]),
                     "gap_between_two_best_means_mm": float(best2.iloc[1] - best2.iloc[0]),
                     "median_sd_of_candidate_residuals_mm": float(st["std"].median()),
                     "max_sd_of_candidate_residuals_mm": float(st["std"].max())})
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "atlas_ties_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


def mode_perturb():
    choice, points = archived()
    base = {r["target"]: r for r in all_registrations(roles=("test",))}
    rows = []
    for eps in (1e-9, 1e-6):
        for pseed in (1, 2, 3):
            for r in all_registrations(roles=("test",), perturb=(eps, pseed)):
                b = base[r["target"]]
                same = r["chosen_atlas"] == b["chosen_atlas"]
                rows.append({"eps_mm": eps, "noise_seed": pseed, "target": r["target"], "atlas_unperturbed": b["chosen_atlas"],
                             "atlas_perturbed": r["chosen_atlas"], "atlas_changed": not same,
                             "max_quick_residual_change_mm": max(abs(c1["quick_residual_mm"] - c0["quick_residual_mm"]) for c0, c1 in zip(b["candidates"], r["candidates"])),
                             "gcz_points_max_change_mm": max_diff(r["pred"], b["pred"]) if same else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "perturbation_sensitivity.csv", index=False)
    s = df.groupby("eps_mm").agg(selections=("atlas_changed", "size"), atlas_changed=("atlas_changed", "sum"),
                                 max_quick_residual_change_mm=("max_quick_residual_change_mm", "max"), median_quick_residual_change_mm=("max_quick_residual_change_mm", "median"),
                                 max_point_change_same_atlas_mm=("gcz_points_max_change_mm", "max")).reset_index()
    s.to_csv(OUT / "perturbation_summary.csv", index=False)
    print(s.to_string(index=False))


def mode_repeat():
    import icp_seed_sensitivity as iss
    res = {}
    for tag in ("repeat_a", "repeat_b"):
        iss.OUT = OUT / tag
        iss.run(0)
        res[tag] = json.loads((OUT / tag / "offset_0.json").read_text())
    stored = json.loads((REPO / "paper" / "outputs" / "icp_seed_sensitivity" / "offset_0.json").read_text())
    strip = lambda d: {k: v for k, v in d.items() if k != "seconds"}  # noqa: E731
    cmp = {"repeat_a_equals_repeat_b": strip(res["repeat_a"]) == strip(res["repeat_b"]),
           "repeat_a_equals_stored_run_20261027": strip(res["repeat_a"]) == strip(stored),
           "GCZ_macro_mae_mm": [res["repeat_a"]["GCZ"]["macro_mae_mm"], res["repeat_b"]["GCZ"]["macro_mae_mm"], stored["GCZ"]["macro_mae_mm"]],
           "GCZRL_macro_mae_mm": [res["repeat_a"]["GCZ-RL"]["macro_mae_mm"], res["repeat_b"]["GCZ-RL"]["macro_mae_mm"], stored["GCZ-RL"]["macro_mae_mm"]],
           "atlas_changed_vs_archived": res["repeat_a"]["atlas_changed_vs_stored"], "seconds": [res["repeat_a"]["seconds"], res["repeat_b"]["seconds"]]}
    (OUT / "repeat_comparison.json").write_text(json.dumps(cmp, indent=1), encoding="utf-8")
    print(json.dumps(cmp, indent=1))


def mode_env():
    from importlib import metadata
    import numpy
    import scipy
    import sklearn
    pk = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    try:
        cfg = numpy.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
    except Exception as e:  # noqa: BLE001
        blas = {"error": str(e)}
    env = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
           "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "blas": blas, "packages": pk}
    (OUT / "environment_lock.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    (OUT / "requirements_lock.txt").write_text("\n".join(pk) + "\n", encoding="utf-8")
    man = {p.name: sha(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "registration_manifest.json"}
    man.update({f"checkpoints/{p.name}": sha(p) for p in sorted((P2 / "checkpoints").glob("*.pkl"))})
    (OUT / "registration_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("environment and manifest written;", len(pk), "packages")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[1:]:
        {"log": mode_log, "ties": mode_ties, "perturb": mode_perturb, "repeat": mode_repeat, "env": mode_env}[m]()
