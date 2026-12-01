"""C03b - Facet joint gap of each adjacent lumbar pair, to interpret the CL distances of c03: for the vertices of the
lower vertebra in the articular region (lateral offset 0.07 <= u <= 0.30, posterior half y_n >= 0.45, upper half
z_n >= 0.5 of its bounding box), the distance to the surface of the vertebra above; reported as the minimum and the 5th
percentile, for the Experimental Dataset and for the vertebrae of the Expert-Annotated Dataset (S01-S03)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from common import LEVELS, OUT, out_dir, write_json

import cases  # noqa: E402

O = out_dir("c03_label_audit")
SUBJ = {"S01": "Verse005", "S02": "Verse561", "S03": "Verse581"}


def gaps(V, source):
    rows = []
    for up, lo in zip(LEVELS[:-1], LEVELS[1:]):
        if V.get(up) is None or V.get(lo) is None:
            continue
        v = V[lo]
        n = (v - v.min(0)) / (v.max(0) - v.min(0))
        sel = v[(np.abs(n[:, 0] - 0.5) >= 0.07) & (np.abs(n[:, 0] - 0.5) <= 0.30) & (n[:, 1] >= 0.45) & (n[:, 2] >= 0.5)]
        d = cKDTree(V[up]).query(sel)[0]
        rows.append({"source": source, "pair": f"{up}-{lo}", "articular_vertices": len(sel), "min_gap_mm": float(d.min()),
                     "p5_gap_mm": float(np.quantile(d, 0.05)), "vertices_within_3mm": int((d <= 3).sum())})
    return rows


def main():
    V = {lv: np.asarray(trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False).vertices) for lv in LEVELS}
    rows = gaps(V, "Experimental Dataset")
    for code, pat in SUBJ.items():
        rows += gaps({lv: cases.mesh(pat, lv, "vtk") for lv in LEVELS}, f"Expert-Annotated {code}")
    df = pd.DataFrame(rows)
    df.to_csv(O / "facet_joint_gaps.csv", index=False)
    summ = df.groupby(df.source.str.startswith("Experimental")).min_gap_mm.agg(["min", "median", "max"]).round(2)
    summ.index = ["Expert-Annotated", "Experimental"] if len(summ) == 2 else summ.index
    write_json(O / "facet_joint_gaps_summary.json", summ.to_dict("index"))
    print(df.round(2).to_string(index=False))
    print(json.dumps(summ.to_dict("index"), indent=1))


if __name__ == "__main__":
    main()
