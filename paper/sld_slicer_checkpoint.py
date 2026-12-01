"""Build the SLD checkpoint of the primary evaluation from the released SLD run inside 3D Slicer with SlicerVMTK.

Input: the landmark files written by external/sld_slicer/sld_slicer_run.py for the three subjects of the Expert-Annotated Dataset
(variant "released": SpineLib.LigamentLandmarks as released; on these subjects no routine fails, so the three variants agree),
in LPS millimetres. Output: part2_patient_loso_14/checkpoints/sld_slicer_vmtk.pkl, read by run_part2.py (default --sld
slicer_vmtk), and paper/outputs/sld_slicer_vmtk/predictions_sld_slicer_vmtk.csv. The earlier checkpoint, computed outside Slicer
with the cross-section approximation of the VMTK centerline (sld_official_medial.pkl), is kept unchanged (run_part2.py --sld
substitute). Points of each class are ordered as code/ligament/sld_official.py orders them (KEY_MAP order, then point index).

Usage: python paper/sld_slicer_checkpoint.py <folder with Verse*_released_landmarks.csv and Verse*_record.json>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
P2 = REPO / "part2_patient_loso_14"
OUT = REPO / "paper" / "outputs" / "sld_slicer_vmtk"
KEY_MAP = {"ALL": ["inferiorALL", "superiorALL"], "PLL": ["inferiorPLL", "superiorPLL"], "LF": ["LF_sup", "LF_inf"], "ISL": ["ISL"],
           "SSL": ["SSL"], "ITL": ["ITL"], "CL": ["CL_left_sup", "CL_right_sup", "CL_left_inf", "CL_right_inf"]}
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
CODE = {"Verse005": "S01", "Verse561": "S02", "Verse581": "S03"}


def main(src: Path):
    pred, diag, rows = {}, {}, []
    for subj, levels in COHORT.items():
        df = pd.read_csv(src / f"{subj}_released_landmarks.csv")
        for c in ("x", "y", "z"):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"^np\.float64\((.*)\)$", r"\1", regex=True))
        rec = json.loads((src / f"{subj}_record.json").read_text())
        info = rec["variants"]["released"]
        assert "fatal" not in info, info.get("fatal")
        diag[CODE[subj]] = {"seconds": info.get("seconds"), "errors": info.get("decomposition_errors", {}),
                            "module_logic_run": rec.get("module_logic_run"), "environment": "3D Slicer + SlicerVMTK"}
        for lv in levels:
            pred[(subj, lv)] = {}
            for lig, keys in KEY_MAP.items():
                parts = []
                for k in keys:
                    g = df[(df.level == lv) & (df.key == k)].sort_values("point_index")
                    if len(g):
                        parts.append(g[["x", "y", "z"]].to_numpy(float))
                pred[(subj, lv)][lig] = np.vstack(parts) if parts else None
                for i, p in enumerate(pred[(subj, lv)][lig] if parts else []):
                    rows.append({"patient": subj, "level": lv, "case": f"{CODE[subj]}_{lv}", "ligament": lig, "point_index": i,
                                 "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "method": "SLD"})
    missing = [(k, l) for k, d in pred.items() for l, v in d.items() if v is None]
    (P2 / "checkpoints" / "sld_slicer_vmtk.pkl").write_bytes(pickle.dumps({"pred": pred, "diag": diag}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "predictions_sld_slicer_vmtk.csv", index=False)
    summary = json.loads((src / "slicer_run_summary.json").read_text())
    (OUT / "provenance.json").write_text(json.dumps({"source_folder": src.name, "slicer": summary.get("slicer_version"),
                                                     "slicer_revision": summary.get("slicer_revision"), "extensions": summary.get("extensions"),
                                                     "packages": summary.get("packages"), "missing_case_classes": [f"{a[0][0]} {a[0][1]} {a[1]}" for a in missing],
                                                     "points": len(rows)}, indent=1), encoding="utf-8")
    print(f"checkpoint written: {len(pred)} vertebrae, {len(rows)} points, missing case-classes {len(missing)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
