"""A02 - ANSYS global (mm) to LPS orientation, determined from anatomy only.

Prespecified rule (no reference landmark and no prediction is used):
  * The transform is a signed axis permutation of the ANSYS global axes (no fine rotation and no
    translation), so the vertebrae keep their raw positions, as the scanner coordinates of the
    training data do.
  * Superior (S): the global axis most parallel to the L5 -> L1 centroid direction, signed towards L1.
  * Left-right: the remaining axis across which each vertebra is most mirror-symmetric.
  * Posterior (P): along the remaining axis, the end at which the vertebra is narrowest in the
    left-right direction (spinous process), compared with the opposite end (vertebral body).
  * Left (L) = P x S, so that the frame is right-handed (LPS); ANSYS global coordinates are
    right-handed, so this assumes that the model geometry is not mirrored.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from common import LEVELS, OUT, out_dir, sha256, write_json

O = out_dir("a02_frame")
SURF = OUT / "a01_audit"


def mirror_error(v, axis):
    w = v.copy()
    c = v[:, axis].mean()
    w[:, axis] = 2 * c - w[:, axis]
    return float(cKDTree(v).query(w)[0].mean())


def end_width(v, ap, lr, frac=0.12):
    lo, hi = v[:, ap].min(), v[:, ap].max()
    span = hi - lo
    low = v[v[:, ap] <= lo + frac * span]
    high = v[v[:, ap] >= hi - frac * span]
    return float(np.ptp(low[:, lr])), float(np.ptp(high[:, lr]))


def main():
    mesh = {lv: trimesh.load(SURF / f"{lv}_outer_recon.stl", process=False) for lv in LEVELS}
    cent = {lv: mesh[lv].vertices.mean(0) for lv in LEVELS}
    sdir = cent["L1"] - cent["L5"]
    sdir /= np.linalg.norm(sdir)
    s_axis = int(np.argmax(np.abs(sdir)))
    s_sign = float(np.sign(sdir[s_axis]))
    rest = [a for a in range(3) if a != s_axis]
    diag = {"superior_direction_unit": sdir.tolist(), "superior_axis": "XYZ"[s_axis], "superior_sign": s_sign,
            "angle_between_spine_axis_and_global_axis_deg": float(np.degrees(np.arccos(abs(sdir[s_axis])))),
            "per_vertebra": {}}
    votes_lr, votes_post = [], []
    for lv in LEVELS:
        v = mesh[lv].vertices
        me = {"XYZ"[a]: mirror_error(v, a) for a in rest}
        lr = min(rest, key=lambda a: me["XYZ"[a]])
        ap = [a for a in rest if a != lr][0]
        w_low, w_high = end_width(v, ap, lr)
        post_sign = 1.0 if w_high < w_low else -1.0          # narrow end = spinous process = posterior
        votes_lr.append(lr)
        votes_post.append((ap, post_sign))
        diag["per_vertebra"][lv] = {"mirror_error_mm": me, "left_right_axis": "XYZ"[lr], "ap_axis": "XYZ"[ap],
                                    "lr_width_at_low_end_mm": w_low, "lr_width_at_high_end_mm": w_high,
                                    "posterior_sign": post_sign}
    assert len(set(votes_lr)) == 1 and len(set(votes_post)) == 1, "vertebrae disagree on the axes"
    lr, (ap, p_sign) = votes_lr[0], votes_post[0]
    e = np.eye(3)
    p_vec = p_sign * e[ap]
    s_vec = s_sign * e[s_axis]
    l_vec = np.cross(p_vec, s_vec)
    R = np.vstack([l_vec, p_vec, s_vec])          # rows: LPS axes expressed in ANSYS global axes
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    t = np.zeros(3)
    # round trip and identical application to mesh and points
    pts = np.random.default_rng(0).normal(size=(100, 3)) * 50
    rt = float(np.abs(((pts @ R.T + t) - t) @ R - pts).max())
    frame = {"rotation": R.round(12).tolist(), "translation_mm": t.tolist(), "determinant": float(np.linalg.det(R)),
             "maps": "p_LPS = R @ p_ANSYS + t (mm); applied identically to meshes and reference points",
             "axis_conventions": {"L": f"{'+' if l_vec[lr] > 0 else '-'}{'XYZ'[lr]} (ANSYS)",
                                  "P": f"{'+' if p_sign > 0 else '-'}{'XYZ'[ap]} (ANSYS)",
                                  "S": f"{'+' if s_sign > 0 else '-'}{'XYZ'[s_axis]} (ANSYS)"},
             "rule": __doc__.strip().splitlines()[2:],
             "round_trip_max_error_mm": rt,
             "derived_by": "anatomical rule in a02_frame.py (no reference landmarks or predictions used)",
             "confirmed_by": "pending confirmation by the model author (handedness: ANSYS global CS assumed right-handed, geometry not mirrored)",
             "input_sha256": {lv: sha256(SURF / f"{lv}_outer_recon.stl") for lv in LEVELS}}
    write_json(O / "frame.json", frame)
    write_json(O / "frame_diagnostics.json", diag)
    print(frame["axis_conventions"], "det", frame["determinant"])
    print({lv: (d["left_right_axis"], d["ap_axis"], round(d["lr_width_at_low_end_mm"], 1), round(d["lr_width_at_high_end_mm"], 1),
                {k: round(x, 2) for k, x in d["mirror_error_mm"].items()}) for lv, d in diag["per_vertebra"].items()})
    print("spine axis tilt from global axis (deg):", round(diag["angle_between_spine_axis_and_global_axis_deg"], 2))


if __name__ == "__main__":
    main()
