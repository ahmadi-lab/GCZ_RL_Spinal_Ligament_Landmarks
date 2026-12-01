"""GCZ-RL2 experiment library: the GCZ-RL residual correction with optional components, all selected inside the
training subjects of an outer fold (nested), never with held-out annotations.

Components (each a configuration dimension):
  features  F0: the 36 GCZ-RL features (gczrl.point_features)
            F1: F0 + multi-scale surface descriptors (geom_features: curvature, shape index, curvedness, PCA shape,
                protrusion, oriented normal; 19) + position of the point inside the bounding box of the calibrated
                zone of its class (3)
  estimator ET-1..ET-4 (the four GCZ-RL Extra Trees), RF, GBR (the random forest and gradient boosting of the
            original regressor comparison), MLP (two hidden layers, early stopping)
  scope     joint (one model for all classes, class one-hot among the features; GCZ-RL) or per class
  gating    kappa = None (GCZ-RL) or kappa in mm: the correction of a point is multiplied by
            w = 1 / (1 + (sigma / kappa)^2), sigma = mean per-axis standard deviation of the tree predictions
            (tree ensembles only); no ground truth is used at inference
  augment   off (GCZ-RL) or one rigidly perturbed copy of every training vertebra (rotation up to 4 degrees about
            each axis through the vertebra centroid; points, residual vectors and surface rotated together)
  alpha     blend weight, the GCZ-RL grid

The correction of a point p_GCZ follows GCZ-RL exactly:
  corr  = project_zone(p_GCZ + w * clip(dp, tau))        (side-locked for ITL and CL)
  final = project_zone(p_GCZ + alpha * (corr - p_GCZ))
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("GCZRL_REPO", HERE.parent))                        # repository root
os.environ.setdefault("GCZRL_RAW_ROOT", str(REPO / "dataset" / "raw"))         # SpineToolkit data (scripts/fetch_data.py)
EXT_OUT = Path(os.environ.get("GCZRL_EXT_OUT", REPO / "external" / "outputs"))  # outputs of external/ (b01, a06, c07)
OUT2 = Path(os.environ.get("GCZRL_EXTENSIONS_OUT", HERE / "outputs"))          # outputs of this folder
MS_DIR = Path(os.environ.get("GCZRL_MS", REPO / "manuscript"))                 # manuscript folder (generated tables)
sys.path.insert(0, str(REPO / "code" / "ligament"))
import cases  # noqa: E402
import gcz  # noqa: E402
import gczrl  # noqa: E402
from data_io import LIGAMENTS, RAW_ROOT, read_vtk_polydata  # noqa: E402

from geom_features import SurfaceGeometry  # noqa: E402

gczrl.SIDE_LOCKED = {"ITL", "CL"}
ALPHAS = [0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.10, 1.20]
KAPPAS = [None, 1.0, 2.0, 4.0]
TREES = {"ET-1", "ET-2", "ET-3", "ET-4", "RF"}


# ------------------------------------------------------------------ zone cache (identical results, faster)
_orig_zone = gczrl.Context.zone


def _cached_zone(self, verts, lig):
    cache = self.__dict__.setdefault("_zone_cache", {})
    k = (id(verts), lig)
    if k not in cache:
        cache[k] = (verts, _orig_zone(self, verts, lig))       # keep verts alive so that id() stays unique
    return cache[k][1]


gczrl.Context.zone = _cached_zone


def _cached_project_to_zone(ctx, verts, pts, lig, ref=None):
    """gczrl.project_to_zone with the k-d trees of the zone cached (the same nearest-vertex queries, identical results)."""
    cand = ctx.zone(verts, lig)
    if len(cand) < 2:
        return pts
    pts = np.atleast_2d(pts).astype(float)
    cache = ctx.__dict__.setdefault("_proj_cache", {})
    if lig not in gczrl.SIDE_LOCKED or ref is None:
        k = (id(verts), lig, None)
        if k not in cache:
            cache[k] = (verts, cand, cKDTree(cand))
        return cand[cache[k][2].query(pts)[1]]
    cx = float(np.asarray(verts, float)[:, 0].mean())
    ref = np.atleast_2d(ref).astype(float)
    out = np.empty_like(pts)
    for i, p in enumerate(pts):
        side = bool(ref[i, 0] >= cx)
        k = (id(verts), lig, side)
        if k not in cache:
            same = cand[(cand[:, 0] >= cx) == side]
            cache[k] = (verts, same, cKDTree(same) if len(same) else None)
        same, tree = cache[k][1], cache[k][2]
        out[i] = same[tree.query(p)[1]] if len(same) else ref[i]
    return out


gczrl.project_to_zone = _cached_project_to_zone


# ------------------------------------------------------------------ geometry
_GEOM = {}


def geometry_of(key, verts=None, faces=None):
    """SurfaceGeometry of a vertebra; key = (patient, level) of the Expert-Annotated Dataset or any hashable key."""
    if key not in _GEOM:
        if verts is None:
            verts, faces = read_vtk_polydata(RAW_ROOT / key[0] / f"{key[0]}_{key[1]}.vtk")
        _GEOM[key] = SurfaceGeometry(verts, faces)
    return _GEOM[key]


def zone_box_position(ctx, verts, p, lig):
    cand = ctx.zone(verts, lig)
    if len(cand) < 2:
        return np.array([0.5, 0.5, 0.5])
    lo, hi = cand.min(0), cand.max(0)
    span = np.where(hi - lo > 1e-6, hi - lo, 1.0)
    return np.clip((np.asarray(p, float) - lo) / span, -0.5, 1.5)


# ------------------------------------------------------------------ estimators
def make_estimator(name, seed_offset=0):
    if name in gczrl.EXTRA_TREES:
        kw = dict(gczrl.EXTRA_TREES[name])
        kw["random_state"] += seed_offset
        return ExtraTreesRegressor(n_jobs=-1, **kw)
    if name == "RF":
        return RandomForestRegressor(n_estimators=420, max_depth=None, min_samples_leaf=1, max_features=0.85, bootstrap=True,
                                     random_state=94 + seed_offset, n_jobs=-1)
    if name == "GBR":
        m = gczrl.make_regressor("GradientBoosting")
        m.estimator.set_params(random_state=95 + seed_offset)
        return m
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                                                            max_iter=3000, early_stopping=True, validation_fraction=0.15,
                                                            n_iter_no_change=40, random_state=97 + seed_offset))
    raise ValueError(name)


def fit(name, X, Y, seed_offset=0):
    return make_estimator(name, seed_offset).fit(X, Y)


def predict(model, name, X):
    """Correction vectors and, for tree ensembles, the per-point uncertainty sigma (mean per-axis tree SD)."""
    dp = np.asarray(model.predict(X), float)
    if name in TREES:
        per_tree = np.stack([t.predict(X) for t in model.estimators_])          # (T, n, 3)
        sigma = per_tree.std(0).mean(1)
    else:
        sigma = np.full(len(X), np.nan)
    return dp, sigma


def weight(sigma, kappa):
    if kappa is None or np.all(np.isnan(sigma)):
        return np.ones_like(sigma, dtype=float) if np.ndim(sigma) else 1.0
    return 1.0 / (1.0 + (np.asarray(sigma, float) / kappa) ** 2)


def correct(ctx_corr, ctx_blend, verts, gp, lig, dp, sigma, radius, kappa, alpha):
    """GCZ-RL correction of the points gp of one class (exactly the GCZ-RL order of operations)."""
    gp = np.atleast_2d(gp).astype(float)
    w = weight(sigma, kappa)
    w = np.broadcast_to(w, (len(gp),))
    corr = np.array([gp[i] + w[i] * gczrl.clip(np.asarray(dp[i], float), radius) for i in range(len(gp))])
    corr = gczrl.project_to_zone(ctx_corr, verts, corr, lig, ref=gp)
    return gczrl.project_to_zone(ctx_blend, verts, gp + float(alpha) * (corr - gp), lig, ref=gp)


def rotation(seed, max_deg=4.0):
    rng = np.random.default_rng(seed)
    a, b, c = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
