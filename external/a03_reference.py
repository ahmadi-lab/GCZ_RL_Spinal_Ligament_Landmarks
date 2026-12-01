"""A03 - Reference set: proposed ligament classes from anatomical position, frozen before inference.

The ANSYS springs carry default names only, so no ligament class was stored in the model.  Each
distinct endpoint location (a01) receives a *proposed* class from its anatomical position on its
own vertebra (LPS frame of a02, AABB-normalized coordinates of the outer surface):

    u = |x_n - 0.5| (0 = midline),  y_n (0 = anterior body surface, 1 = spinous process tip)
    u >= 0.30                      ITL  (transverse-process region)
    0.12 <= u < 0.30               CL   (facet region)
    u < 0.12 and y_n < 0.25        ALL  (anterior surface of the body)
    u < 0.12 and 0.25 <= y_n < 0.50  PLL  (posterior wall of the body)
    u < 0.12 and 0.50 <= y_n < 0.70  LF   (laminae, behind the spinal canal)
    u < 0.12 and 0.70 <= y_n < 0.88  ISL  (between the spinous processes)
    u < 0.12 and y_n >= 0.88         SSL  (spinous-process tip)

Neither the spring stiffness nor any prediction enters the rule; stiffness is only reported for
the reviewer.  The labels are retrospective and require confirmation by the model author; until
then they are reported as provisional.  Primary reference coordinates are the raw endpoint
locations (predeclared); their closest points on the outer surface are a sensitivity variant.
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh

from common import LEVELS, OUT, out_dir, sha256, write_json

O = out_dir("a03_reference")
A01, A02 = OUT / "a01_audit", OUT / "a02_frame"
RULE = [("ITL", "u >= 0.30"), ("CL", "0.12 <= u < 0.30"), ("ALL", "y_n < 0.25"), ("PLL", "0.25 <= y_n < 0.50"),
        ("LF", "0.50 <= y_n < 0.70"), ("ISL", "0.70 <= y_n < 0.88"), ("SSL", "y_n >= 0.88")]
COLORS = {"ALL": "#0072B2", "PLL": "#56B4E9", "LF": "#009E73", "ISL": "#E69F00", "SSL": "#D55E00",
          "ITL": "#CC79A7", "CL": "#000000"}


def classify(u, yn):
    if u >= 0.30:
        return "ITL", u - 0.30
    if u >= 0.12:
        return "CL", min(u - 0.12, 0.30 - u)
    for lab, lo, hi in (("ALL", -1, 0.25), ("PLL", 0.25, 0.50), ("LF", 0.50, 0.70), ("ISL", 0.70, 0.88), ("SSL", 0.88, 9)):
        if lo <= yn < hi:
            margin = min(yn - lo if lo > -1 else 1, hi - yn if hi < 9 else 1, 0.12 - u)
            return lab, margin
    raise ValueError


def canal_walls(v, cx, z, half=2.0):
    """Anterior and posterior wall of the spinal canal on the midline at height z (largest gap in y)."""
    sl = v[(np.abs(v[:, 0] - cx) < half) & (np.abs(v[:, 2] - z) < half)]
    if len(sl) < 10:
        return np.nan, np.nan
    y = np.sort(sl[:, 1])
    gaps = np.diff(y)
    i = int(np.argmax(gaps))
    return float(y[i]), float(y[i + 1]) if gaps[i] > 4 else (np.nan, np.nan)


def main():
    pred_dir = OUT / "a06_predict"
    assert not pred_dir.exists(), "reference must be frozen before any external prediction exists"
    frame = json.loads((A02 / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    loc = pd.read_csv(A01 / "unique_endpoint_locations.csv")
    iv = pd.read_csv(A01 / "intervertebral_endpoints.csv")
    rows = []
    meshes = {}
    for lv in LEVELS:
        m = trimesh.load(A01 / f"{lv}_outer_recon.stl", process=False)
        v = np.asarray(m.vertices) @ R.T + t
        meshes[lv] = v
        lo, hi = v.min(0), v.max(0)
        cx = float(v[:, 0].mean())
        for _, r in loc[loc.Vertebra == lv].iterrows():
            p = np.array([r.X_mm, r.Y_mm, r.Z_mm]) @ R.T + t
            q = np.array([r.closest_X_mm, r.closest_Y_mm, r.closest_Z_mm]) @ R.T + t
            n = (p - lo) / (hi - lo)
            u, yn = abs(n[0] - 0.5), n[1]
            lab, margin = classify(u, yn)
            ya, yp = canal_walls(v, cx, p[2])
            rows.append({"LocationID": r.LocationID, "Vertebra": lv, "X_mm": p[0], "Y_mm": p[1], "Z_mm": p[2],
                         "Xs_mm": q[0], "Ys_mm": q[1], "Zs_mm": q[2], "surface_distance_mm": r.surface_distance_mm,
                         "inside_outer_surface": r.inside_outer_surface, "x_n": n[0], "y_n": yn, "z_n": n[2], "u_lateral": u,
                         "dx_from_x_centroid_mm": p[0] - cx, "side": "midline" if u < 0.12 else ("left" if p[0] > cx else "right"),
                         "canal_anterior_wall_y_mm": ya, "canal_posterior_wall_y_mm": yp,
                         "ProposedLigament": lab, "rule_margin": margin, "n_springs": r.n_endpoints,
                         "ObjectIds": r.ObjectIds, "stiffness_values_N_per_m": r.stiffness_values, "cranial_end": r.cranial_end})
    ref = pd.DataFrame(rows)
    # spring-level consistency: both ends of a spring should receive the same class
    lab_of = dict(zip(ref.LocationID, ref.ProposedLigament))
    iv["ProposedLigament"] = iv.LocationID.map(lab_of)
    sp = iv.groupby("ObjectId").ProposedLigament.agg(lambda x: "|".join(sorted(set(x))))
    mixed = sp[sp.str.contains(r"\|")]
    ref["ReviewStatus"] = "proposed"
    ref["ConfirmedLigament"] = ""
    ref["Reviewer"] = ""
    ref["ReviewDate"] = ""
    ref["Notes"] = ""
    ref.to_csv(O / "reference_frozen.csv", index=False)
    blinded = ref[["LocationID", "Vertebra", "X_mm", "Y_mm", "Z_mm", "surface_distance_mm", "n_springs", "ObjectIds",
                   "stiffness_values_N_per_m", "cranial_end"]].copy()
    blinded["Ligament (ALL, PLL, LF, ISL, SSL, ITL, CL, other, uncertain)"] = ""
    blinded["Reviewer"] = ""
    blinded["Date"] = ""
    blinded["Rationale"] = ""
    blinded.to_csv(O / "review_packet_blinded.csv", index=False)
    freeze = {"frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "reference_frozen_sha256": sha256(O / "reference_frozen.csv"),
              "predictions_existed_at_freeze": pred_dir.exists(),
              "frame_sha256": sha256(A02 / "frame.json"),
              "n_locations": len(ref), "proposed_class_counts": ref.ProposedLigament.value_counts().to_dict(),
              "per_level_class_counts": ref.groupby(["Vertebra", "ProposedLigament"]).size().unstack(fill_value=0).to_dict("index"),
              "springs_with_ends_in_different_classes": {int(k): v for k, v in mixed.items()},
              "min_rule_margin": float(ref.rule_margin.min()),
              "locations_within_0.03_of_a_rule_boundary": ref[ref.rule_margin < 0.03].LocationID.tolist(),
              "label_status": "provisional: retrospectively inferred from anatomical position; awaiting confirmation by the model author",
              "rule": RULE}
    write_json(O / "freeze.json", freeze)
    # review figures: three orthogonal views per vertebra, numbered points
    for blind in (True, False):
        fig, axs = plt.subplots(5, 3, figsize=(12, 18))
        for i, lv in enumerate(LEVELS):
            v = meshes[lv]
            sel = ref[ref.Vertebra == lv]
            for j, (a, b, name) in enumerate([(0, 2, "posterior view (x left, z up)"), (1, 2, "lateral view (y posterior, z up)"),
                                              (0, 1, "axial view (x left, y posterior)")]):
                ax = axs[i, j]
                ax.scatter(v[::4, a], v[::4, b], s=0.2, c="#bdbdbd", alpha=0.35, linewidths=0)
                for _, r in sel.iterrows():
                    c = "#d62728" if blind else COLORS[r.ProposedLigament]
                    pa, pb = [r.X_mm, r.Y_mm, r.Z_mm][a], [r.X_mm, r.Y_mm, r.Z_mm][b]
                    ax.scatter(pa, pb, s=22, c=c, edgecolors="white", linewidths=0.4, zorder=3)
                    ax.annotate(r.LocationID.split("-")[1], (pa, pb), fontsize=6, xytext=(2, 2), textcoords="offset points")
                ax.set_aspect("equal")
                ax.set_title(f"{lv}: {name}", fontsize=8)
                ax.tick_params(labelsize=6)
                if j == 0:
                    ax.invert_xaxis()   # posterior view: patient's left on the viewer's left
        if not blind:
            for lab, c in COLORS.items():
                axs[0, 0].scatter([], [], c=c, s=20, label=lab)
            axs[0, 0].legend(fontsize=6, loc="lower left", title="proposed", title_fontsize=6)
        fig.suptitle("ANSYS lumbar model: manually specified spring attachment locations (LPS, mm)"
                     + (" - blinded" if blind else " - proposed classes (unconfirmed)"), fontsize=10)
        fig.tight_layout()
        fig.savefig(O / ("review_packet_blinded.png" if blind else "review_packet_proposed.png"), dpi=200)
        plt.close(fig)
    print(json.dumps({k: freeze[k] for k in ("proposed_class_counts", "springs_with_ends_in_different_classes", "min_rule_margin",
                                             "locations_within_0.03_of_a_rule_boundary")}, indent=1))
    print(pd.DataFrame(freeze["per_level_class_counts"]).T.to_string())


if __name__ == "__main__":
    main()
