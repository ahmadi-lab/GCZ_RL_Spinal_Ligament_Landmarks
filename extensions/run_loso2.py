"""Patient-level LOSO on the Expert-Annotated Dataset (14 lumbar vertebrae, 3 subjects) for GCZ-RL and the GCZ-RL2
variants, with every choice made by the inner leave-one-subject-out on the two training subjects of each fold.

The GCZ geometry of every fold (test and training-side GCZ points) is read from the checkpoints of the primary
evaluation, so all variants correct identical GCZ points. Held-out annotations are read only by evaluate_loso2.py.
Predictions on the Experimental Dataset are written with the frozen fold models (experimental_predictions.csv) and are
not scored here.

Usage: python run_loso2.py [--seed-offset K] [--tag NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import trimesh

import gczrl2 as g2
from gczrl2 import ALPHAS, KAPPAS, TREES, cases, gczrl, LIGAMENTS

P2 = g2.REPO / "part2_patient_loso_14"
EXT = g2.EXT_OUT
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
CODE = {"Verse005": "S01", "Verse561": "S02", "Verse581": "S03"}
ETS = ["ET-1", "ET-2", "ET-3", "ET-4"]
# configurations: (features, estimator, scope, augmentation)
CONFIGS = ([("F0", e, "joint", False) for e in ETS] + [("F1", e, "joint", False) for e in ETS] + [("F0", e, "class", False) for e in ETS]
           + [("F0", e, "joint", True) for e in ETS] + [("F0", e, "joint", False) for e in ("RF", "GBR", "MLP")])
FAMILIES = {
    "GCZ-RL": lambda c, k: c[0] == "F0" and c[1] in ETS and c[2] == "joint" and not c[3] and k is None,
    "Geometry-aware": lambda c, k: c[0] == "F1" and c[1] in ETS and c[2] == "joint" and not c[3] and k is None,
    "Confidence-aware": lambda c, k: c[0] == "F0" and c[1] in ETS and c[2] == "joint" and not c[3],
    "Ligament-specific": lambda c, k: c[0] == "F0" and c[1] in ETS and c[2] == "class" and not c[3] and k is None,
    "Geometry+confidence": lambda c, k: c[0] == "F1" and c[1] in ETS and c[2] == "joint" and not c[3],
    "Augmentation": lambda c, k: c[0] == "F0" and c[1] in ETS and c[2] == "joint" and c[3] and k is None,
    "Random forest": lambda c, k: c[1] == "RF" and k is None,
    "Gradient boosting": lambda c, k: c[1] == "GBR",
    "MLP": lambda c, k: c[1] == "MLP",
}
MARGIN = 0.02     # GCZ-RL2 adopts a non-GCZ-RL configuration only if it lowers the inner-LOSO MAE of the class by >= 2 %
LOG = []


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    LOG.append(line)


def keys_of(subjects):
    return [(s, lv) for s in subjects for lv in COHORT[s]]


def cfg_name(c):
    return f"{c[0]}|{c[1]}|{c[2]}|{'aug' if c[3] else 'noaug'}"


def aug_seed(key, off):
    return int(hashlib.sha256(f"{key}-{off}".encode()).hexdigest()[:8], 16)


class Fold:
    def __init__(self, test_subject, seed_offset):
        self.off = seed_offset
        self.test_subject = test_subject
        self.train_subjects = [s for s in COHORT if s != test_subject]
        self.train_keys, self.test_keys = keys_of(self.train_subjects), keys_of([test_subject])
        self.tag = f"fold_held_{CODE[test_subject]}"
        self.geo = pickle.loads((P2 / "checkpoints" / f"{self.tag}_gcz.pkl").read_bytes())
        self.verts_of = lambda k: cases.mesh(*k, "vtk")
        self.labels = lambda k: cases.landmarks(*k) if k in self.train_keys else None
        train = {k: {"verts": self.verts_of(k), "gt": self.labels(k)} for k in self.train_keys}
        self.train = train
        self.ctx = gczrl.make_context(train)
        self.inner_ctx = {s: gczrl.make_context({k: v for k, v in train.items() if k[0] != s}) for s in self.train_subjects}

    # ---------------------------------------------------------------- rows
    def build_rows(self):
        rows = []
        for key in self.train_keys:
            verts = self.verts_of(key)
            cx = float(verts[:, 0].mean())
            gp_all, gt_all = self.geo["train_gcz"].get(key) or {}, self.labels(key) or {}
            for lig in LIGAMENTS:
                gp, gt = gp_all.get(lig), gt_all.get(lig)
                if gp is None or gt is None or len(gp) == 0 or len(gt) == 0:
                    continue
                gp = np.atleast_2d(gp).astype(float)
                res = gczrl.residuals(gp, gt)
                for i in range(len(gp)):
                    rows.append(dict(key=key, subj=key[0], lig=lig, i=i, mir=False, aug=False, pt=gp[i], res=res[i]))
                    if lig in gczrl.BILATERAL:
                        pm, rm = gp[i].copy(), res[i].copy()
                        pm[0] = 2 * cx - pm[0]
                        rm[0] = -rm[0]
                        rows.append(dict(key=key, subj=key[0], lig=lig, i=i, mir=True, aug=False, pt=pm, res=rm))
        self.rows = rows
        X0 = np.array([gczrl.point_features(self.ctx, self.verts_of(r["key"]), r["pt"], r["lig"], r["key"][1], key=r["key"]) for r in rows])
        G = np.array([g2.geometry_of(r["key"]).describe(r["pt"]) for r in rows])
        Z = np.array([g2.zone_box_position(self.ctx, self.verts_of(r["key"]), r["pt"], r["lig"]) for r in rows])
        self.X = {"F0": X0, "F1": np.hstack([X0, G, Z])}
        self.Y = np.array([r["res"] for r in rows])
        self.subj = np.array([r["subj"] for r in rows])
        self.lig = np.array([r["lig"] for r in rows])
        self.mir = np.array([r["mir"] for r in rows])
        self.radius = gczrl.correction_radius(self.Y, [(r["subj"], r["key"][1], r["lig"], r["mir"]) for r in rows])
        self.inner_rad = {s: gczrl.correction_radius(self.Y[self.subj != s], [(r["subj"], r["key"][1], r["lig"], r["mir"]) for r in rows if r["subj"] != s])
                          for s in self.train_subjects}
        # augmented copies: one small rigid rotation per training vertebra
        arows, AX0, AG, AZ = [], [], [], []
        for key in self.train_keys:
            verts = self.verts_of(key)
            vt, faces = g2.read_vtk_polydata(g2.RAW_ROOT / key[0] / f"{key[0]}_{key[1]}.vtk")
            c = verts.mean(0)
            R = g2.rotation(aug_seed(key, self.off))
            vr = (verts - c) @ R.T + c
            vr.setflags(write=False)
            geo_r = g2.SurfaceGeometry((vt - c) @ R.T + c, faces)
            kkey = (key[0], key[1], "aug", self.off)
            for r in [r for r in rows if r["key"] == key]:
                pr = (r["pt"] - c) @ R.T + c
                arows.append(dict(r, aug=True, pt=pr, res=r["res"] @ R.T))
                AX0.append(gczrl.point_features(self.ctx, vr, pr, r["lig"], key[1], key=kkey))
                AG.append(geo_r.describe(pr))
                AZ.append(g2.zone_box_position(self.ctx, vr, pr, r["lig"]))
        self.arows = arows
        AX0 = np.array(AX0)
        self.AX = {"F0": AX0, "F1": np.hstack([AX0, np.array(AG), np.array(AZ)])}
        self.AY = np.array([r["res"] for r in arows])
        self.asubj = np.array([r["subj"] for r in arows])
        self.alig = np.array([r["lig"] for r in arows])
        # inner held-out features (inner context, original rows only, GCZ-RL order)
        self.inner_X = {}
        for s in self.train_subjects:
            hctx = self.inner_ctx[s]
            for key in [k for k in self.train_keys if k[0] == s]:
                verts = self.verts_of(key)
                for lig in LIGAMENTS:
                    gp, gt = (self.geo["train_gcz"].get(key) or {}).get(lig), (self.labels(key) or {}).get(lig)
                    if gp is None or gt is None or len(gp) == 0 or len(gt) == 0:
                        continue
                    gp = np.atleast_2d(gp).astype(float)
                    f0 = np.array([gczrl.point_features(hctx, verts, p, lig, key[1], key=key) for p in gp])
                    gg = np.array([g2.geometry_of(key).describe(p) for p in gp])
                    zz = np.array([g2.zone_box_position(hctx, verts, p, lig) for p in gp])
                    self.inner_X[(s, key, lig)] = {"F0": f0, "F1": np.hstack([f0, gg, zz]), "gp": gp, "gt": np.atleast_2d(gt)}
        # test features (outer context)
        self.test_X = {}
        for key in self.test_keys:
            verts = self.verts_of(key)
            for lig, gp in (self.geo["test_gcz"].get(key) or {}).items():
                if gp is None or len(gp) == 0:
                    continue
                gp = np.atleast_2d(gp).astype(float)
                f0 = np.array([gczrl.point_features(self.ctx, verts, p, lig, key[1], key=key) for p in gp])
                gg = np.array([g2.geometry_of(key).describe(p) for p in gp])
                zz = np.array([g2.zone_box_position(self.ctx, verts, p, lig) for p in gp])
                self.test_X[(key, lig)] = {"F0": f0, "F1": np.hstack([f0, gg, zz]), "gp": gp}

    # ---------------------------------------------------------------- models
    def training_set(self, cfg, exclude_subject=None, lig=None):
        feat, est, scope, aug = cfg
        m = np.ones(len(self.Y), bool) if exclude_subject is None else self.subj != exclude_subject
        if scope == "class":
            m &= self.lig == lig
        X, Y = self.X[feat][m], self.Y[m]
        if aug:
            am = np.ones(len(self.AY), bool) if exclude_subject is None else self.asubj != exclude_subject
            if scope == "class":
                am &= self.alig == lig
            X, Y = np.vstack([X, self.AX[feat][am]]), np.vstack([Y, self.AY[am]])
        return X, Y

    def inner_predictions(self, cfg):
        feat, est, scope, aug = cfg
        out = {}
        for s in self.train_subjects:
            models = {}
            if scope == "joint":
                X, Y = self.training_set(cfg, s)
                models = {lig: g2.fit(est, X, Y, self.off) for lig in [None]}
            items = [((s_, key, lig), d) for (s_, key, lig), d in self.inner_X.items() if s_ == s]
            groups = {}
            for (k, d) in items:                     # one prediction call per model (identical per-row results, faster)
                groups.setdefault(k[2] if scope == "class" else None, []).append((k, d))
            for gkey, members in groups.items():
                if scope == "class" and gkey not in models:
                    X, Y = self.training_set(cfg, s, gkey)
                    models[gkey] = g2.fit(est, X, Y, self.off) if len(X) >= 5 else None
                model = models[gkey]
                Xall = np.vstack([d[feat] for _, d in members])
                if model is None:
                    dp_all, sg_all = np.zeros((len(Xall), 3)), np.full(len(Xall), np.nan)
                else:
                    dp_all, sg_all = g2.predict(model, est, Xall)
                i0 = 0
                for k, d in members:
                    n_ = len(d[feat])
                    out[k] = (dp_all[i0:i0 + n_], sg_all[i0:i0 + n_])
                    i0 += n_
        return out

    def grid(self, cfg, preds):
        rows = []
        kappas = KAPPAS if cfg[1] in TREES else [None]
        for lig in LIGAMENTS:
            recs = [(s, key, d) for (s, key, l), d in self.inner_X.items() if l == lig]
            for kappa in kappas:
                for a in ALPHAS:
                    errs = []
                    for s, key, d in recs:
                        dp, sg = preds[(s, key, lig)]
                        fin = g2.correct(self.inner_ctx[s], self.ctx, self.verts_of(key), d["gp"], lig, dp, sg,
                                         float(self.inner_rad[s].get(lig, np.inf)), kappa, a)
                        e = gczrl.mae(fin, d["gt"])
                        if e is not None:
                            errs.append(e)
                    rows.append({"fold": self.tag, "config": cfg_name(cfg), "features": cfg[0], "estimator": cfg[1], "scope": cfg[2],
                                 "augment": cfg[3], "ligament": lig, "kappa": -1.0 if kappa is None else kappa, "alpha": a,
                                 "inner_loso_mae_mm": float(np.mean(errs)) if errs else float("nan")})
        return rows

    def final_model(self, cfg, lig, cache):
        k = (cfg, lig if cfg[2] == "class" else None)
        if k not in cache:
            X, Y = self.training_set(cfg, None, lig)
            cache[k] = g2.fit(cfg[1], X, Y, self.off) if len(X) >= 5 else None
        return cache[k]


def select(grid, fam_rule):
    g = grid[[fam_rule(c, None if k < 0 else k) for c, k in zip(grid.cfg, grid.kappa)]]
    return g.sort_values(["inner_loso_mae_mm", "estimator", "alpha", "kappa", "config"]).iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tag", default="run0")
    a = ap.parse_args()
    out = g2.OUT2 / a.tag
    (out / "models").mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    a06 = pd.read_csv(EXT / "a06_predict" / "predictions.csv")
    exp_geo = {}
    frame = json.loads((EXT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    for lv in ["L1", "L2", "L3", "L4", "L5"]:
        # one entry per surface point, as in the primary evaluation and in external/a06 (29 November 2026); the STL triangle list
        # repeats every vertex for each incident triangle
        m = trimesh.load(EXT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        v0 = np.asarray(m.vertices, float)
        u, inv = np.unique(v0, axis=0, return_inverse=True)
        v = u @ R0.T + t0
        v.setflags(write=False)
        exp_geo[lv] = (v, inv.reshape(-1)[np.asarray(m.faces, np.int64)])
    grid_all, sel_rows, predA, predB, timing = [], [], [], [], {}
    for test_subject in COHORT:
        t0f = time.time()
        F = Fold(test_subject, a.seed_offset)
        F.build_rows()
        log(f"{F.tag}: {len(F.rows)} rows (+{len(F.arows)} augmented), features ready in {time.time() - t0f:.0f} s")
        grid = []
        for cfg in CONFIGS:
            t1 = time.time()
            preds = F.inner_predictions(cfg)
            grid += F.grid(cfg, preds)
            timing.setdefault(cfg_name(cfg), 0.0)
            timing[cfg_name(cfg)] += time.time() - t1
        grid = pd.DataFrame(grid)
        grid["cfg"] = [tuple([f, e, s, au]) for f, e, s, au in zip(grid.features, grid.estimator, grid.scope, grid.augment)]
        grid_all.append(grid.drop(columns="cfg"))
        selection = {}
        for lig in LIGAMENTS:
            gl = grid[grid.ligament == lig]
            for fam, rule in FAMILIES.items():
                selection[(fam, lig)] = select(gl, rule)
            best_all = select(gl, lambda c, k: any(r(c, k) for r in FAMILIES.values()))
            base = selection[("GCZ-RL", lig)]
            selection[("GCZ-RL2", lig)] = best_all if best_all.inner_loso_mae_mm <= (1 - MARGIN) * base.inner_loso_mae_mm else base
        cache = {}
        for (fam, lig), r in selection.items():
            cfg, kappa, alpha = r.cfg, (None if r.kappa < 0 else r.kappa), r.alpha
            sel_rows.append({"fold": F.tag, "family": fam, "ligament": lig, "config": cfg_name(cfg), "kappa": r.kappa, "alpha": alpha,
                             "inner_loso_mae_mm": r.inner_loso_mae_mm})
            model = F.final_model(cfg, lig, cache)
            for key in F.test_keys:
                d = F.test_X.get((key, lig))
                if d is None:
                    continue
                dp, sg = (np.zeros((len(d["gp"]), 3)), np.full(len(d["gp"]), np.nan)) if model is None else g2.predict(model, cfg[1], d[cfg[0]])
                fin = g2.correct(F.ctx, F.ctx, F.verts_of(key), d["gp"], lig, dp, sg, F.radius[lig], kappa, alpha)
                w = np.broadcast_to(g2.weight(sg, kappa), (len(d["gp"]),))
                for i in range(len(fin)):
                    predA.append({"family": fam, "fold": F.tag, "patient": key[0], "level": key[1], "case": f"{CODE[key[0]]}_{key[1]}", "ligament": lig,
                                  "point_index": i, "x": fin[i, 0], "y": fin[i, 1], "z": fin[i, 2], "gcz_x": d["gp"][i, 0], "gcz_y": d["gp"][i, 1],
                                  "gcz_z": d["gp"][i, 2], "dp_x": dp[i, 0], "dp_y": dp[i, 1], "dp_z": dp[i, 2], "sigma": sg[i], "weight": float(w[i])})
            # Experimental Dataset: frozen fold model, GCZ points of a06 for this fold (scored separately)
            gB = a06[(a06.fold == F.tag) & (a06.method == "GCZ") & (a06.ligament == lig)]
            for lv, gg in gB.groupby("level"):
                gp = gg.sort_values("point_index")[["x", "y", "z"]].to_numpy(float)
                vB, fB = exp_geo[lv]
                geoB = g2.geometry_of(("EXP", lv), vB, fB)
                f0 = np.array([gczrl.point_features(F.ctx, vB, p, lig, lv, key=("EXP", lv)) for p in gp])
                X = f0 if cfg[0] == "F0" else np.hstack([f0, np.array([geoB.describe(p) for p in gp]),
                                                         np.array([g2.zone_box_position(F.ctx, vB, p, lig) for p in gp])])
                dp, sg = (np.zeros((len(gp), 3)), np.full(len(gp), np.nan)) if model is None else g2.predict(model, cfg[1], X)
                fin = g2.correct(F.ctx, F.ctx, vB, gp, lig, dp, sg, F.radius[lig], kappa, alpha)
                for i in range(len(fin)):
                    predB.append({"family": fam, "fold": F.tag, "level": lv, "ligament": lig, "point_index": i, "x": fin[i, 0], "y": fin[i, 1],
                                  "z": fin[i, 2], "dp_x": dp[i, 0], "dp_y": dp[i, 1], "dp_z": dp[i, 2], "sigma": sg[i]})
        bundle = {"selection": {f"{fam}|{lig}": {"config": cfg_name(r.cfg), "kappa": r.kappa, "alpha": r.alpha} for (fam, lig), r in selection.items()
                                if fam in ("GCZ-RL", "GCZ-RL2")},
                  "models": {f"{cfg_name(k[0])}|{k[1]}": m for k, m in cache.items()
                             if any(cfg_name(r.cfg) == cfg_name(k[0]) for (fam, lig), r in selection.items() if fam == "GCZ-RL2")},
                  "correction_radius_mm": F.radius, "thresholds": F.ctx.thresholds, "benchmark_prior": F.ctx.bench_norm, "seed_offset": a.seed_offset}
        joblib.dump(bundle, out / "models" / f"{F.tag}_gczrl2.joblib", compress=3)
        log(f"{F.tag}: done in {time.time() - t0f:.0f} s; GCZ-RL2 " + ", ".join(
            f"{l}={cfg_name(selection[('GCZ-RL2', l)].cfg)}/k={selection[('GCZ-RL2', l)].kappa}/a={selection[('GCZ-RL2', l)].alpha}" for l in LIGAMENTS))
        del F, cache
    pd.concat(grid_all).to_csv(out / "inner_grid.csv.gz", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selection.csv", index=False)
    pd.DataFrame(predA).to_csv(out / "predictions_expert_annotated.csv", index=False)
    pd.DataFrame(predB).to_csv(out / "experimental_predictions.csv", index=False)
    json.dump({"seed_offset": a.seed_offset, "seconds": round(time.time() - t_all, 1), "inner_seconds_per_config": {k: round(v, 1) for k, v in timing.items()},
               "configs": [cfg_name(c) for c in CONFIGS], "families": list(FAMILIES) + ["GCZ-RL2"], "margin": MARGIN, "kappas": KAPPAS, "alphas": ALPHAS},
              open(out / "run_record.json", "w"), indent=1)
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
