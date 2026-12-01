"""Shared paths and helpers for the Experimental Dataset (lumbar spine geometry of an ANSYS model).

The scripts live in external/ of the repository.  Paths (environment variables, with defaults):
  GCZRL_REPO        repository root holding the outputs of run_part2.py (default: parent of external/)
  GCZRL_RAW_ROOT    raw SpineToolkit data from scripts/fetch_data.py (default: dataset/raw)
  GCZRL_ANSYS_ROOT  ANSYS exports, not redistributed: ligament_coordinates.csv, ligament_details.csv,
                    ligament_merged_verified.csv, and vertebra_export/L*_nodes.csv, L*_elements.csv
                    (default: external/ansys_source_exports)
  GCZRL_STAGING     optional earlier staging surfaces reference/L*_outer.stl, only compared with the
                    reconstruction in a01 (default: GCZRL_ANSYS_ROOT/staging)
  GCZRL_EXT_OUT     outputs (default: external/outputs)
  GCZRL_MS          manuscript folder for generated tables and the text check (default: manuscript)
  GCZRL_EXTENSIONS_OUT outputs of extensions/ (default: extensions/outputs)
  GCZRL_CANDIDATES  candidate package ANSYS_Crosses_Only_20261124, not redistributed (default: external/ansys_candidates)
  GCZRL_MS_TOOLS    manuscript build scripts of the submission package, used by c06 only
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
REPO = Path(os.environ.get("GCZRL_REPO", WORK.parent))
FINAL = REPO          # scripts read the fold models from FINAL/"baseline"/"repo" in the working copy; see BASE below
BASE = REPO           # repository with part2_patient_loso_14/outputs/models (written by run_part2.py)
RAW = Path(os.environ.get("GCZRL_RAW_ROOT", REPO / "dataset" / "raw"))
os.environ["GCZRL_RAW_ROOT"] = str(RAW)
ANSYS = Path(os.environ.get("GCZRL_ANSYS_ROOT", WORK / "ansys_source_exports"))
EXTRACTED = ANSYS
KIT = Path(os.environ.get("GCZRL_STAGING", ANSYS / "staging"))
OUT = Path(os.environ.get("GCZRL_EXT_OUT", WORK / "outputs"))
MS_DIR = Path(os.environ.get("GCZRL_MS", REPO / "manuscript"))
EXTENSIONS_DIR = REPO / "extensions"                                          # extension experiments (negative result)
EXTENSIONS_OUT = Path(os.environ.get("GCZRL_EXTENSIONS_OUT", EXTENSIONS_DIR / "outputs"))
sys.path.insert(0, str(REPO / "code" / "ligament"))

LEVELS = ["L1", "L2", "L3", "L4", "L5"]
BODY_LEVEL = {f"{k}\\NONE": f"L{k}" for k in range(1, 6)}   # ANSYS lumbar bodies 1-5 (verified in a01)
LIGAMENTS = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def out_dir(name: str) -> Path:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------ exact point-to-surface distance
def point_triangle_distance(p, tri):
    """Exact distance from points p (N,3) to triangles tri (M,3,3); returns (N,) min distance and
    (N,3) closest points.  Ericson, Real-Time Collision Detection, 5.1.5 (Voronoi regions)."""
    p = np.atleast_2d(np.asarray(p, float))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    best_d = np.full(len(p), np.inf)
    best_q = np.zeros_like(p)
    for i, x in enumerate(p):
        ap = x - a
        d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
        bp = x - b
        d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
        cp = x - c
        d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        q = np.empty_like(a)
        done = np.zeros(len(a), bool)
        m = (d1 <= 0) & (d2 <= 0); q[m] = a[m]; done |= m                       # vertex A
        m = ~done & (d3 >= 0) & (d4 <= d3); q[m] = b[m]; done |= m              # vertex B
        m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0)                           # edge AB
        t = np.divide(d1, d1 - d3, out=np.zeros_like(d1), where=(d1 - d3) != 0)
        q[m] = a[m] + t[m, None] * ab[m]; done |= m
        m = ~done & (d6 >= 0) & (d5 <= d6); q[m] = c[m]; done |= m              # vertex C
        m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0)                           # edge AC
        t = np.divide(d2, d2 - d6, out=np.zeros_like(d2), where=(d2 - d6) != 0)
        q[m] = a[m] + t[m, None] * ac[m]; done |= m
        m = ~done & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)             # edge BC
        den = (d4 - d3) + (d5 - d6)
        t = np.divide(d4 - d3, den, out=np.zeros_like(den), where=den != 0)
        q[m] = b[m] + t[m, None] * (c[m] - b[m]); done |= m
        m = ~done                                                                 # face interior
        den = va + vb + vc
        v = np.divide(vb, den, out=np.zeros_like(den), where=den != 0)
        w = np.divide(vc, den, out=np.zeros_like(den), where=den != 0)
        q[m] = a[m] + v[m, None] * ab[m] + w[m, None] * ac[m]
        dist = np.linalg.norm(q - x, axis=1)
        j = int(np.argmin(dist))
        best_d[i], best_q[i] = dist[j], q[j]
    return best_d, best_q


def winding_number(p, verts, faces):
    """Generalized winding number of points p w.r.t. a closed, consistently oriented mesh
    (about 1 inside, about 0 outside).  Van Oosterom-Strackee solid angles."""
    p = np.atleast_2d(np.asarray(p, float))
    tri = verts[faces]
    out = np.empty(len(p))
    for i, x in enumerate(p):
        a, b, c = tri[:, 0] - x, tri[:, 1] - x, tri[:, 2] - x
        la, lb, lc = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la \
            + np.einsum("ij,ij->i", c, a) * lb
        out[i] = 2 * np.arctan2(num, den).sum() / (4 * np.pi)
    return out


def sld_classes():
    """Classes for which the SLD of the paper (released implementation, 3D Slicer + SlicerVMTK; c21) has output on the
    Experimental Dataset, in the class order of the paper."""
    import pandas as _pd
    p = _pd.read_csv(OUT / "c21_sld_full" / "predictions_sld_slicer_released.csv")
    return [c for c in ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"] if c in set(p.ligament)]
