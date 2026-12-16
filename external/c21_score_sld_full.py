"""C21 - SLD on the Experimental Dataset, completed and scored with GCZ and GCZ-RL against the identical frozen reference.

SLD predictions (no training): the released SpineToolkit code executed
  * in 3D Slicer 5.12.4 with the SlicerVMTK centerline extraction (external/sld_slicer/sld_slicer_run.py; outputs/c19_sld_slicer)
  * outside Slicer with the VMTK substitute (c20_sld_standalone_variants.py; outputs/c20_sld_standalone)
each in three variants: released (one try block), routine_isolation, vertebra_isolation (see the scripts).
GCZ and GCZ-RL: the stored frozen predictions of the three folds (a06), unchanged.
Reference: the 69 frozen candidates of version 1 (b01_revised/reference_revised.csv; SHA-256 checked); they are expert-guided
candidates, not physician-approved ground truth. Version 2 (29 CL/ITL candidates moved, not clinically verified) is scored
separately as exploratory. Scoring: c02_score_all (Hungarian matching within vertebra and class, metrics of code/ligament/metrics.py).

A method's macro average over the seven classes is reported only when it has output for every class of every vertebra. Where SLD has
output for only some vertebra-class cases, GCZ and GCZ-RL are scored on exactly those cases as well (matched-case comparison).
Outputs: outputs/c21_sld_full/
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LEVELS, OUT, out_dir, sha256, write_json
import c02_score_all as c2  # noqa: E402

O = out_dir("c21_sld_full")
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
KEY_MAP = {"ALL": ["inferiorALL", "superiorALL"], "PLL": ["inferiorPLL", "superiorPLL"], "LF": ["LF_sup", "LF_inf"], "ISL": ["ISL"],
           "SSL": ["SSL"], "ITL": ["ITL"], "CL": ["CL_left_sup", "CL_right_sup", "CL_left_inf", "CL_right_inf"]}
KEY2CLS = {k: c for c, ks in KEY_MAP.items() for k in ks}
ENVS = {"slicer_vmtk": ("3D Slicer 5.12.4 + SlicerVMTK", OUT / "c19_sld_slicer"),
        "standalone": ("outside Slicer, VMTK substitute", OUT / "c20_sld_standalone")}
VARIANTS = ["released", "routine_isolation", "vertebra_isolation"]


def sld_predictions(env, variant):
    f = ENVS[env][1] / f"Experimental_{variant}_landmarks.csv"
    df = pd.read_csv(f)
    for c in ("x", "y", "z"):                     # files written by numpy 2 may carry the repr "np.float64(...)"
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"^np\.float64\((.*)\)$", r"\1", regex=True))
    df["ligament"] = df.key.map(KEY2CLS)
    unknown = sorted(set(df[df.ligament.isna()].key))
    assert not unknown, unknown
    rows = []
    for (lv, lig), g in df.groupby(["level", "ligament"]):
        g = g.sort_values(["key", "point_index"])
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append({"fold": "none (no training)", "method": f"SLD [{env}, {variant}]", "level": lv, "ligament": lig,
                         "point_index": i, "x": r.x, "y": r.y, "z": r.z})
    return pd.DataFrame(rows, columns=["fold", "method", "level", "ligament", "point_index", "x", "y", "z"])


def coverage(P_one, ref):
    rows = []
    for lig in CLASSES:
        r = ref[ref.ProposedLigament == lig]
        lv_out = [lv for lv in LEVELS if (P_one.get(("EXP", lv)) or {}).get(lig) is not None]
        rows.append({"ligament": lig, "vertebrae_with_output": len(lv_out), "vertebrae": len(LEVELS),
                     "levels_with_output": ",".join(lv_out), "reference_points": len(r),
                     "reference_points_on_vertebrae_with_output": int(r.Vertebra.isin(lv_out).sum())})
    return pd.DataFrame(rows)


def main():
    ref = pd.read_csv(OUT / "b01_revised" / "reference_revised.csv")
    audit = json.loads((OUT / "b01_revised" / "audit.json").read_text())
    assert sha256(OUT / "b01_revised" / "reference_revised.csv") == audit["reference_revised_sha256"]
    gt = c2.gt_of(ref)
    P = c2.load(OUT / "a06_predict" / "predictions.csv", ["GCZ", "GCZ-RL"])
    preds = []
    for env in ENVS:
        for v in VARIANTS:
            df = sld_predictions(env, v)
            preds.append(df)
            tmp = O / f"_tmp_{env}_{v}.csv"
            df.to_csv(tmp, index=False)
            P.update(c2.load(tmp))
            tmp.unlink()
    pd.concat(preds).to_csv(O / "sld_predictions_all_variants.csv", index=False)
    # the SLD predictions of the paper: the released implementation in its intended environment (3D Slicer + SlicerVMTK), and,
    # reported separately, the same run with per-vertebra error isolation
    sld_predictions("slicer_vmtk", "released").assign(method="SLD").to_csv(O / "predictions_sld_slicer_released.csv", index=False)
    sld_predictions("slicer_vmtk", "vertebra_isolation").assign(method="SLD, per-vertebra error isolation").to_csv(
        O / "predictions_sld_slicer_vertebra_isolation.csv", index=False)
    C, D = c2.case_table(P, gt, "v1")
    C.to_csv(O / "case_metrics.csv", index=False)
    D.assign(dists=D.dists.apply(lambda x: ";".join(f"{v:.6f}" for v in x))).to_csv(O / "matched_distances.csv", index=False)
    S = c2.summary_rows(C, D, CLASSES)
    S.to_csv(O / "summary.csv", index=False)
    # per class: MAE, Pass@5, coverage, for every method (GCZ, GCZ-RL: mean over the three folds)
    pc = []
    for m in sorted(set(C.method)):
        g = C[C.method == m]
        Pm = next(v for k, v in P.items() if k[1] == m)
        cov = coverage(Pm, ref).set_index("ligament")
        for lig in CLASSES:
            q = g[(g.ligament == lig) & ~g.missing_prediction]
            dd = D[(D.method == m) & (D.ligament == lig)]
            rate = [((x <= 5).mean() * 100) for x in dd.dists if len(x)]
            pc.append({"method": m, "ligament": lig, "folds": int(g.fold.nunique()),
                       "mae_mm": float(q.groupby("fold").mae_mm.mean().mean()) if len(q) else np.nan,
                       "pass5_pct": float(np.mean(rate)) if rate else np.nan,
                       "case_classes_with_output": int(len(q) / max(g.fold.nunique(), 1)),
                       **cov.loc[lig].to_dict()})
    PC = pd.DataFrame(pc)
    PC.to_csv(O / "per_class.csv", index=False)
    # matched-case comparison: GCZ and GCZ-RL on exactly the vertebra-class cases where an SLD variant has output
    mc = []
    for env in ENVS:
        for v in VARIANTS:
            m = f"SLD [{env}, {v}]"
            cases = C[(C.method == m) & ~C.missing_prediction][["level", "ligament"]]
            key = set(map(tuple, cases.to_numpy()))
            for meth in ("GCZ", "GCZ-RL", m):
                g = C[(C.method == meth) & C[["level", "ligament"]].apply(tuple, axis=1).isin(key)]
                per = g.groupby(["fold", "ligament"]).mae_mm.mean().groupby("ligament").mean()
                mc.append({"sld_variant": m, "method": meth, "cases": len(key), "classes": ",".join([c for c in CLASSES if c in per.index]),
                           "macro_mae_on_sld_cases_mm": float(per.mean()) if len(per) else np.nan,
                           **{f"mae_{c}": float(per.get(c, np.nan)) for c in CLASSES}})
    MC = pd.DataFrame(mc)
    MC.to_csv(O / "matched_case_comparison.csv", index=False)
    # per vertebra and class: which SLD outputs exist, and their errors
    pv = C.groupby(["method", "level", "ligament"]).agg(mae_mm=("mae_mm", "mean"), n_pred=("n_pred", "mean"), n_ref=("n_ref", "first"),
                                                         missing=("missing_prediction", "all")).reset_index()
    pv.to_csv(O / "per_vertebra_class.csv", index=False)
    # exploratory: candidate version 2 (identical predictions); c15 needs c02, which needs this script,
    # so the first pass runs without it and REPRODUCE_PAPER.ps1 runs this script again after c15
    V2 = OUT / "c15_candidate_v2" / "reference_candidate_v2.csv"
    if V2.exists():
        v2 = pd.read_csv(V2)
        C2, D2 = c2.case_table(P, c2.gt_of(v2), "v2_exploratory")
        S2 = c2.summary_rows(C2, D2, CLASSES)
        S2.to_csv(O / "summary_v2_exploratory.csv", index=False)
    else:
        print("candidate version 2 table not there yet (c15): exploratory summary skipped in this pass")
    rec = {"reference_v1_sha256": sha256(OUT / "b01_revised" / "reference_revised.csv"), "reference_files_modified": False,
           "gcz_gczrl_predictions": "a06_predict/predictions.csv (frozen; unchanged)",
           "sld_variant_points": {f"{e}/{v}": int(len(sld_predictions(e, v))) for e in ENVS for v in VARIANTS},
           "complete_seven_class_output": {m: bool(S[(S.method == m)].complete_output.all()) for m in sorted(set(S.method))}}
    write_json(O / "summary.json", rec)
    pd.set_option("display.width", 250)
    print(PC.pivot_table(index="ligament", columns="method", values="mae_mm").reindex(CLASSES).round(2).to_string())
    print(PC[PC.method.str.startswith("SLD")].pivot_table(index="ligament", columns="method", values="vertebrae_with_output").reindex(CLASSES).to_string())
    print(MC[MC.sld_variant.str.contains("slicer")][["sld_variant", "method", "cases", "classes", "macro_mae_on_sld_cases_mm"]].round(3).to_string())


if __name__ == "__main__":
    main()
