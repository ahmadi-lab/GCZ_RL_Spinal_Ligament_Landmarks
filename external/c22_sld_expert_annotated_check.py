"""C22 - Check of the VMTK substitute on the Expert-Annotated Dataset: the released SLD in 3D Slicer with SlicerVMTK
(outputs/c19_sld_slicer) against the stored SLD output of the primary evaluation (part2 checkpoint, computed outside Slicer with
the cross-section medial approximation of the centerline), on the 14 lumbar vertebrae with the expert annotations and the metrics
of the primary evaluation (code/ligament/metrics.py). Also scores the standalone variants of c20 (released must reproduce the stored
output). Nothing is fitted. Output: outputs/c22_sld_expert_annotated/
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir, write_json

CF = BASE
sys.path.insert(0, str(CF / "code" / "ligament"))
import cases  # noqa: E402
from data_io import SUBJECT_CODE  # noqa: E402
from metrics import evaluate, summarize, table_from_csv  # noqa: E402

O = out_dir("c22_sld_expert_annotated")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
KEY_MAP = {"ALL": ["inferiorALL", "superiorALL"], "PLL": ["inferiorPLL", "superiorPLL"], "LF": ["LF_sup", "LF_inf"], "ISL": ["ISL"],
           "SSL": ["SSL"], "ITL": ["ITL"], "CL": ["CL_left_sup", "CL_right_sup", "CL_left_inf", "CL_right_inf"]}
KEY2CLS = {k: c for c, ks in KEY_MAP.items() for k in ks}
SUBJ = ["Verse005", "Verse561", "Verse581"]


def read_variant(folder, variant):
    out = {}
    for s in SUBJ:
        f = folder / f"{s}_{variant}_landmarks.csv"
        if not f.exists():
            return None
        df = pd.read_csv(f)
        for c in ("x", "y", "z"):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"^np\.float64\((.*)\)$", r"\1", regex=True))
        df["ligament"] = df.key.map(KEY2CLS)
        for (lv, lig), g in df.groupby(["level", "ligament"]):
            # the order of the released snapping: keys in KEY_MAP order, points in index order (as sld_official.run_subject)
            g = g.assign(o=g.key.map({k: i for i, k in enumerate(KEY_MAP[lig])})).sort_values(["o", "point_index"])
            out.setdefault((s, lv), {})[lig] = g[["x", "y", "z"]].to_numpy(float)
    return out


def max_dev(a, b):
    worst, n = 0.0, 0
    for k in set(a) | set(b):
        for lig in CLASSES:
            pa, pb = (a.get(k) or {}).get(lig), (b.get(k) or {}).get(lig)
            if pa is None or pb is None or not len(pa) or not len(pb):
                continue
            d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
            r, c = linear_sum_assignment(d)
            worst = max(worst, float(d[r, c].max()))
            n += 1
    return worst, n


def main():
    # the earlier primary SLD (outside Slicer, VMTK substitute), archived when the primary outputs were regenerated with the 3D Slicer SLD
    stored = table_from_csv(CF / "part2_patient_loso_14" / "outputs" / "sld_substitute_archive" / "predictions_sld.csv")
    gt = {k: cases.landmarks(*k) for k in stored}
    runs = {"stored primary SLD (outside Slicer, VMTK substitute)": stored}
    for env, folder in (("slicer_vmtk", OUT / "c19_sld_slicer"), ("standalone", OUT / "c20_sld_standalone")):
        for v in ("released", "routine_isolation", "vertebra_isolation"):
            p = read_variant(folder, v)
            if p is not None:
                runs[f"SLD [{env}, {v}]"] = p
    rows, per = [], []
    for name, p in runs.items():
        df = evaluate(p, gt, name, subject_of=lambda k: SUBJECT_CODE[k[0]])
        s = summarize(df, CLASSES)
        dev, n = max_dev(p, stored)
        rows.append({"run": name, "macro_mae_mm": s["macro_mae_mm"], "pass5_pct": s["pass5_case_ligament_mean"],
                     "missing_case_classes": s["missing_case_ligaments"], "case_classes": s["case_ligaments"],
                     "max_deviation_from_stored_mm": dev, "case_classes_compared": n,
                     **{f"mae_{c}": s["per_ligament_mae_mm"].get(c) for c in CLASSES}})
        for subj, g in df.groupby("subject"):
            per.append({"run": name, "subject": subj, "macro_mae_mm": summarize(g, CLASSES)["macro_mae_mm"]})
    R = pd.DataFrame(rows)
    R.to_csv(O / "summary.csv", index=False)
    pd.DataFrame(per).to_csv(O / "per_subject.csv", index=False)
    write_json(O / "summary.json", R.to_dict("records"))
    pd.set_option("display.width", 250)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
