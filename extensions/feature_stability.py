"""Stability of the surface descriptors (geom_features) across specimens, at the GCZ points (no annotations used).

For every descriptor and class: the standardized mean difference (SMD, difference of means over the pooled SD) between each
pair of subjects of the Expert-Annotated Dataset (largest pair reported), and between the Expert-Annotated and the
Experimental Dataset. Descriptive only: no model choice uses it (the GCZ-RL2 features were fixed before).
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import trimesh

import gczrl2 as g2
from geom_features import NAMES

P2 = g2.REPO / "part2_patient_loso_14" / "outputs"
EXT = g2.EXT_OUT
OUT = g2.OUT2 / "diagnosis"
OUT.mkdir(parents=True, exist_ok=True)


def smd(a, b):
    s = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float(abs(a.mean() - b.mean()) / s) if s > 1e-12 else 0.0


def main():
    gz = pd.read_csv(P2 / "predictions_gcz.csv")
    rows = []
    for (pat, lv, lig), g in gz.groupby(["patient", "level", "ligament"]):
        geo = g2.geometry_of((pat, lv))
        for p in g[["x", "y", "z"]].to_numpy(float):
            rows.append({"dataset": "Expert-Annotated", "subject": pat, "ligament": lig, **dict(zip(NAMES, geo.describe(p)))})
    a06 = pd.read_csv(EXT / "a06_predict" / "predictions.csv")
    a06 = a06[(a06.method == "GCZ") & (a06.fold == "fold_held_S01")]
    frame = json.loads((EXT / "a02_frame" / "frame.json").read_text())
    for lv, g in a06.groupby("level"):
        m = trimesh.load(EXT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        u, inv = np.unique(np.asarray(m.vertices, float), axis=0, return_inverse=True)   # one entry per surface point (as a06)
        geo = g2.geometry_of(("EXP", lv), u @ np.array(frame["rotation"]).T + np.array(frame["translation_mm"]), inv.reshape(-1)[np.asarray(m.faces)])
        for (lig,), h in g.groupby(["ligament"]):
            for p in h[["x", "y", "z"]].to_numpy(float):
                rows.append({"dataset": "Experimental", "subject": "EXP", "ligament": lig, **dict(zip(NAMES, geo.describe(p)))})
    D = pd.DataFrame(rows)
    res = []
    for f in NAMES:
        A = D[D.dataset == "Expert-Annotated"]
        subj = [smd(A[A.subject == s1][f], A[A.subject == s2][f]) for s1, s2 in itertools.combinations(sorted(A.subject.unique()), 2)]
        within_cls = [smd(A[(A.subject == s1) & (A.ligament == l)][f], A[(A.subject == s2) & (A.ligament == l)][f])
                      for l in A.ligament.unique() for s1, s2 in itertools.combinations(sorted(A.subject.unique()), 2)
                      if (A[(A.subject == s1) & (A.ligament == l)].shape[0] > 2 and A[(A.subject == s2) & (A.ligament == l)].shape[0] > 2)]
        ab = [smd(A[A.ligament == l][f], D[(D.dataset == "Experimental") & (D.ligament == l)][f]) for l in A.ligament.unique()
              if D[(D.dataset == "Experimental") & (D.ligament == l)].shape[0] > 2]
        res.append({"feature": f, "max_SMD_between_subjects": max(subj), "median_SMD_between_subjects_within_class": float(np.median(within_cls)),
                    "median_SMD_expert_vs_experimental_within_class": float(np.median(ab))})
    R = pd.DataFrame(res)
    R.to_csv(OUT / "feature_stability.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
