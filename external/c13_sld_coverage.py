"""C13 - Coverage of the method comparison: which method was evaluated for which class on which dataset, on which cases,
with the reason for every unavailable result, and the checks that all methods were scored identically.

Expert-Annotated Dataset: part2 per-case metrics (GCZ, GCZ-RL, SLD). Experimental Dataset: c02 case metrics (GCZ, GCZ-RL,
frozen folds; SLD, the released implementation in 3D Slicer + SlicerVMTK, c21). The reasons come from the 3D Slicer run record
(c19_sld_slicer); nothing is imputed. Writes outputs/c13_coverage/{coverage.csv, coverage_checks.json, tab_s_coverage.tex}.
Final comparison structure (29 November 2026): the manuscript compares GCZ, GCZ-RL, and SLD on the Expert-Annotated Dataset and
GCZ and GCZ-RL on the Experimental Dataset, where SLD could not be evaluated consistently across the seven classes. coverage.csv
keeps the Experimental SLD rows (column compared_in_manuscript = False); the table rows of the supplement omit them.
"""
from __future__ import annotations

import json

import pandas as pd

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, OUT, out_dir, write_json

O = out_dir("c13_coverage")
P2 = BASE / "part2_patient_loso_14" / "outputs"   # primary outputs with the 3D Slicer + SlicerVMTK SLD
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def main():
    A = pd.read_csv(P2 / "per_vertebra_per_ligament_metrics.csv")
    C = pd.read_csv(OUT / "c02_score" / "case_metrics.csv")
    C = C[C.subset == "all"]
    # SLD of the paper: released implementation in 3D Slicer + SlicerVMTK; reasons from its run record (routine isolation and
    # per-vertebra isolation variants, external/sld_slicer/sld_slicer_run.py)
    st = json.loads((OUT / "c19_sld_slicer" / "Experimental_record.json").read_text())["variants"]
    ri, vi = st["routine_isolation"]["routine_status"], st["vertebra_isolation"]["routine_status"]
    reason = {"CL": f"released CL routine raised an error at the first joint, L5-L4 (facet contact region empty; {ri['CL:all']}); the six routines share one error handler",
              "ISL": f"released ISL routine raised an error on L5 (spinous region of 68 points; {vi['ISL:L5']})",
              "LF": "LF routine uses the CL landmarks, which were not produced; no LF landmark",
              "SSL": f"cancelled by the CL error in the released implementation; run alone, it fails on L5 ({vi['SSL:L5']})",
              "ITL": f"cancelled by the CL error in the released implementation; run alone, it fails on L5 ({vi['ITL:L5']})"}
    rows = []
    for lig in CLASSES:
        for m in ("GCZ", "GCZ-RL", "SLD"):
            a = A[(A.method == m) & (A.ligament == lig)]
            rows.append({"dataset": "Expert-Annotated", "method": m, "class": lig, "cases_with_output": int((~a.missing_prediction).sum()),
                         "cases": len(a), "evaluated": bool((~a.missing_prediction).all()), "reason_if_unavailable": ""})
            c = C[(C.method == m) & (C.ligament == lig)]
            n_out = int((~c.missing_prediction).sum())
            rows.append({"dataset": "Experimental", "method": m, "class": lig, "cases_with_output": n_out, "cases": len(c),
                         "evaluated": n_out == len(c) and len(c) > 0, "reason_if_unavailable": "" if n_out else reason.get(lig, "no output")})
    cov = pd.DataFrame(rows)
    cov["compared_in_manuscript"] = ~((cov.dataset == "Experimental") & (cov.method == "SLD"))
    cov.to_csv(O / "coverage.csv", index=False)
    ex = C[C.method.isin(["GCZ", "GCZ-RL", "SLD"])]
    shared = ex[ex.ligament.isin(sorted(set(C[(C.method == "SLD") & ~C.missing_prediction].ligament)))]
    checks = {
        "experimental_same_reference_counts_for_all_methods": bool(ex.groupby(["method", "level", "ligament"]).n_ref.first().unstack("method").nunique(axis=1).max() == 1),
        "experimental_sld_classes": sorted(C[(C.method == "SLD") & ~C.missing_prediction].ligament.unique().tolist()),
        "experimental_shared_cases_per_method": shared[~shared.missing_prediction].groupby("method").size().to_dict(),
        "metric_code": "code/ligament/metrics.py evaluate() for every method (Hungarian matching within vertebra and class; Euclidean distance in mm)",
        "seven_class_macro_reported_for_sld_experimental": False,
        "experimental_methods_compared_in_manuscript": ["GCZ", "GCZ-RL"],
        "experimental_gcz_gczrl_all_classes_all_cases": bool(cov[(cov.dataset == "Experimental") & cov.method.isin(["GCZ", "GCZ-RL"])].evaluated.all()),
        "expert_annotated_all_methods_all_classes": bool(cov[cov.dataset == "Expert-Annotated"].evaluated.all())}
    write_json(O / "coverage_checks.json", checks)
    lines = []
    for lig in CLASSES:
        cells = []
        for ds, methods in (("Expert-Annotated", ("GCZ", "GCZ-RL", "SLD")), ("Experimental", ("GCZ", "GCZ-RL"))):
            for m in methods:
                r = cov[(cov.dataset == ds) & (cov.method == m) & (cov["class"] == lig)].iloc[0]
                cells.append(f"{r.cases_with_output}/{r.cases}" if r.cases_with_output else "n/o")
        lines.append(f"{lig} & " + " & ".join(cells) + " \\\\")
    (O / "tab_s_coverage.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(cov.pivot_table(index="class", columns=["dataset", "method"], values="cases_with_output").reindex(CLASSES).to_string())
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
