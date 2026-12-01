"""Multi-scale local surface descriptors at arbitrary points of a vertebral surface mesh (no annotations used).

For a point p and radius r, the vertices within r of the vertex nearest to p form the neighbourhood.
  * outward unit normal n: area-weighted vertex normals of the neighbourhood (mesh oriented outward)
  * quadric fit h(u, v) = a u^2 + b u v + c v^2 + d u + e v + f in the tangent frame of n; principal curvatures
    k1 >= k2 are the eigenvalues of [[2a, b], [b, 2c]]; mean H, Gaussian K, shape index
    SI = (2/pi) arctan((k1 + k2) / (k1 - k2)) in [-1, 1], curvedness C = sqrt((k1^2 + k2^2) / 2)
  * PCA of the neighbourhood: linearity, planarity, sphericity (eigenvalue ratios)
  * protrusion: signed distance of p from the neighbourhood centroid along n, divided by r
All quantities are in mm or 1/mm and do not depend on the mesh resolution beyond the sampling of the neighbourhood;
the local vertex density is deliberately not used (it differs between mesh sources).
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

RADII = (2.5, 5.0)
NAMES = [f"{q}_r{r}" for r in RADII for q in ("H", "K", "SI", "C", "lin", "plan", "sph", "prot")] + ["n_x", "n_y", "n_z"]


class SurfaceGeometry:
    def __init__(self, verts, faces):
        m = trimesh.Trimesh(np.asarray(verts, float), np.asarray(faces, np.int64), process=False)
        if not m.is_winding_consistent:
            trimesh.repair.fix_winding(m)
        if m.is_watertight and m.volume < 0:
            m.invert()                                  # outward orientation
        self.v = np.asarray(m.vertices, float)
        self.n = np.asarray(m.vertex_normals, float)
        self.tree = cKDTree(self.v)

    def describe(self, p):
        p = np.asarray(p, float)
        i0 = int(self.tree.query(p)[1])
        out = []
        n_main = None
        for r in RADII:
            idx = self.tree.query_ball_point(self.v[i0], r)
            if len(idx) < 8:
                idx = self.tree.query(self.v[i0], k=min(12, len(self.v)))[1]
            q = self.v[idx]
            n = self.n[idx].mean(0)
            n = n / (np.linalg.norm(n) + 1e-12)
            if n_main is None:
                n_main = n
            t1 = np.cross(n, [1.0, 0.0, 0.0])
            if np.linalg.norm(t1) < 0.1:
                t1 = np.cross(n, [0.0, 1.0, 0.0])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
            d = q - self.v[i0]
            u, w, h = d @ t1, d @ t2, d @ n
            A = np.column_stack([u * u, u * w, w * w, u, w, np.ones_like(u)])
            try:
                coef = np.linalg.lstsq(A, h, rcond=None)[0]
                S = np.array([[2 * coef[0], coef[1]], [coef[1], 2 * coef[2]]])
                k = np.sort(np.linalg.eigvalsh(S))[::-1]
            except np.linalg.LinAlgError:
                k = np.zeros(2)
            k1, k2 = float(k[0]), float(k[1])
            H, K = 0.5 * (k1 + k2), k1 * k2
            SI = float(2 / np.pi * np.arctan2(k1 + k2, k1 - k2)) if abs(k1 - k2) > 1e-9 else (1.0 if k1 > 0 else -1.0 if k1 < 0 else 0.0)
            C = float(np.sqrt(0.5 * (k1 * k1 + k2 * k2)))
            ev = np.sort(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)))[::-1] if len(q) > 3 else np.array([1.0, 0.0, 0.0])
            ev = np.maximum(ev, 1e-12)
            lin, plan, sph = (ev[0] - ev[1]) / ev[0], (ev[1] - ev[2]) / ev[0], ev[2] / ev[0]
            prot = float((p - q.mean(0)) @ n / r)
            out += [H, K, SI, C, lin, plan, sph, prot]
        return np.asarray(out + list(n_main), float)
