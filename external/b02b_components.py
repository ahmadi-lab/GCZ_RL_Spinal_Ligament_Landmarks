"""B02b - Post hoc (added after the primary scoring of b02): components of the deviation between each revised
candidate landmark and its nearest same-class prediction, in the LPS frame, and the normalized position of the
candidates and of the predictions of each class. Descriptive only; nothing is fitted or selected."""
from __future__ import annotations

import numpy as np
import pandas as pd
import trimesh

from common import LEVELS, OUT, out_dir

O = out_dir("b02_score")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def normalized(points, verts):
    lo, hi = verts.min(0), verts.max(0)
    return (points - lo) / (hi - lo)


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    pr = pd.read_csv(OUT / "a06_predict" / "predictions.csv")
    V = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) for lv in LEVELS}
    rows, pos = [], []
    for (fold, m), g in pr[pr.method.isin(["GCZ", "GCZ-RL"])].groupby(["fold", "method"]):
        for c in ref.itertuples():
            p = g[(g.level == c.Vertebra) & (g.ligament == c.ProposedLigament)][["x", "y", "z"]].to_numpy(float)
            if not len(p):
                continue
            q = np.array([c.X_mm, c.Y_mm, c.Z_mm])
            d = p - q
            j = int(np.argmin(np.linalg.norm(d, axis=1)))
            rows.append({"fold": fold, "method": m, "CandidateID": c.CandidateID, "level": c.Vertebra, "ligament": c.ProposedLigament,
                         "distance_mm": float(np.linalg.norm(d[j])), "abs_LR_mm": abs(d[j, 0]), "abs_AP_mm": abs(d[j, 1]), "abs_SI_mm": abs(d[j, 2])})
        for (lv, lig), h in g.groupby(["level", "ligament"]):
            n = normalized(h[["x", "y", "z"]].to_numpy(float), V[lv])
            for a in n:
                pos.append({"source": m, "fold": fold, "level": lv, "ligament": lig, "z_n": a[2], "y_n": a[1], "u_lateral": abs(a[0] - 0.5)})
    for c in ref.itertuples():
        a = normalized(np.array([[c.X_mm, c.Y_mm, c.Z_mm]]), V[c.Vertebra])[0]
        pos.append({"source": "candidate", "fold": "", "level": c.Vertebra, "ligament": c.ProposedLigament, "z_n": a[2], "y_n": a[1], "u_lateral": abs(a[0] - 0.5)})
    comp = pd.DataFrame(rows)
    comp.to_csv(O / "posthoc_deviation_components.csv", index=False)
    s = comp.groupby(["method", "ligament"])[["distance_mm", "abs_LR_mm", "abs_AP_mm", "abs_SI_mm"]].mean().round(2)
    s.to_csv(O / "posthoc_deviation_components_summary.csv")
    P = pd.DataFrame(pos)
    P.to_csv(O / "posthoc_normalized_positions.csv", index=False)
    ps = P.groupby(["source", "ligament"])[["z_n", "y_n", "u_lateral"]].agg(["mean", "std"]).round(3)
    ps.to_csv(O / "posthoc_normalized_positions_summary.csv")
    print(s.to_string())
    print(ps.loc[(slice(None), ["ITL", "CL", "ALL", "PLL"]), :].to_string())
    unchanged_vs_alpha()


def unchanged_vs_alpha():
    """Blend weight alpha selected by the inner validation of each archived fold model, and how many of the
    vertebra-class cases left unchanged by GCZ-RL (|delta| <= 0.01 mm) belong to classes with alpha = 0."""
    import joblib
    from common import BASE
    pdiff = pd.read_csv(OUT / "b02_score" / "paired_differences.csv")
    rows = []
    for fold in ("fold_held_S01", "fold_held_S02", "fold_held_S03"):
        b = joblib.load(BASE / "part2_patient_loso_14" / "outputs" / "models" / f"{fold}_extra_trees.joblib")
        alpha = {k: float(v[1]) for k, v in b["selection"].items()}
        g = pdiff[pdiff.fold == fold]
        un = g[g.delta_mae_mm_RL_minus_GCZ.abs() <= 0.01]
        rows.append({"fold": fold, **{f"alpha_{k}": alpha.get(k) for k in CLASSES}, "unchanged_cases": len(un),
                     "unchanged_with_alpha0": int(un.ligament.map(alpha).eq(0).sum()), "cases_with_alpha0": int(g.ligament.map(alpha).eq(0).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(O / "unchanged_cases_vs_alpha.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
