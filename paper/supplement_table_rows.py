"""Table rows of Supplementary Tables S17-S21 and S32, written from the outputs of the analysis scripts.

  tab_s_subject_uncertainty.tex   S17  subject-level, hierarchical, and vertebra-level uncertainty   paper/subject_level_statistics.py
  tab_s_loso_sensitivity.tex      S18  leave-one-subject-out sensitivity                              paper/subject_level_statistics.py
  tab_s_registration_diff.tex     S19  registrations whose recomputed atlas differs                   paper/registration_audit.py
  tab_s_qc_counts.tex             S20  anatomical review of the 69 candidates by class                external/c11_anatomical_qc.py
  tab_s_error_qc.tex              S21  point-level errors by review status and class                  external/c12_experimental_error_analysis.py
  tab_s_sld_env.tex               S32  SLD in 3D Slicer against the earlier run outside Slicer        external/c22_sld_expert_annotated_check.py

Usage (from the repository root):
  python paper/supplement_table_rows.py                 # writes the rows to manuscript/tables
  python paper/supplement_table_rows.py --check         # compares the rows with manuscript/tables, writes nothing

The Experimental Dataset outputs are read from GCZRL_EXT_OUT (default external/outputs); they exist only where the inputs of
external/ are available (see external/README.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CF = ROOT / "paper" / "outputs"
EXT = Path(os.environ.get("GCZRL_EXT_OUT", ROOT / "external" / "outputs"))
TABLES = ROOT / "manuscript" / "tables"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]
f1, f2, f3 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")


def neg(x, d=2):
    return ("$-$" if x < 0 else "") + f"{abs(x):.{d}f}"


def n(x, d=3):
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")


def rows_subject_uncertainty(S):
    u, rows = S["uncertainty"], []
    for other in ("GCZ", "SLD"):
        a, h, v = u[f"subject_level_vs_{other}"], u[f"hierarchical_bootstrap_vs_{other}"], u[f"vertebra_level_vs_{other}"]
        rows.append(f"GCZ-RL vs {other} & {neg(a['mean_mm'], 3)} & {neg(a['t_interval95_df2_mm'][0])} to {neg(a['t_interval95_df2_mm'][1])} & "
                    f"{a['exact_sign_flip_p_two_sided']:.2f} & {neg(h['percentile_ci95_mm'][0])} to {neg(h['percentile_ci95_mm'][1])} & "
                    f"{neg(v['difference_mm'], 3)} & {neg(v['cluster_bootstrap_ci95_mm'][0])} to {neg(v['cluster_bootstrap_ci95_mm'][1])} & "
                    + (f"{v['wilcoxon_p_98_cases']:.2f}" if v["wilcoxon_p_98_cases"] >= 0.01 else "$<$0.001") + " \\\\")
    return rows


def rows_loso_sensitivity(S):
    return [f"{'none (pooled)' if r['excluded_subject'] == 'none' else r['excluded_subject']} & {r['vertebrae']} & {f3(r['GCZ_mm'])} & "
            f"{f3(r['GCZRL_mm'])} & {f3(r['SLD_mm'])} & {f1(r['reduction_pct'])} & {neg(r['GCZRL_minus_SLD_mm'], 3)} \\\\"
            for r in S["leave_one_subject_out"]]


def rows_registration_diff():
    L = pd.read_csv(CF / "registration_audit" / "registration_log.csv")
    return [f"{r.fold} & {'held out' if r.role == 'test' else 'training'} & {r.target.replace('_', ' ')} & "
            f"{r.archived_atlas.replace('_', ' ')} ({f2(r.quick_residual_archived_atlas_mm)}) & "
            f"{r.chosen_atlas_recomputed.replace('_', ' ')} ({f2(r.quick_residual_chosen_mm)}) & "
            + ("identical" if r.forced_archived_atlas_max_diff_mm < 1e-9 else "different (ICP converged differently)") + " \\\\"
            for r in L[~L.same_atlas].itertuples()]


def rows_qc_counts():
    qc = pd.read_csv(EXT / "c11_anatomical_qc" / "anatomical_qc_table.csv")
    ct = qc.groupby(["Ligament_provisional", "QC_status"]).size().unstack(fill_value=0).reindex(CLASSES).fillna(0).astype(int)
    rows = [f"{c} & {int(ct.loc[c].sum())} & {ct.loc[c].get('consistent', 0)} & {ct.loc[c].get('questionable', 0)} & "
            f"{ct.loc[c].get('inconsistent with expert convention', 0)} \\\\" for c in CLASSES]
    return rows + ["\\midrule", f"All & {len(qc)} & {int((qc.QC_status == 'consistent').sum())} & {int((qc.QC_status == 'questionable').sum())} & "
                                f"{int((qc.QC_status == 'inconsistent with expert convention').sum())} \\\\"]


def rows_error_qc():
    E = pd.read_csv(EXT / "c12_error_analysis" / "by_qc_status.csv").set_index("Anatomical_QC_Status")
    PL = pd.read_csv(EXT / "c12_error_analysis" / "per_ligament.csv").set_index("Ligament")
    row = lambda t, k: (f"{k} & {int(t.loc[k, 'n'])} & {f2(t.loc[k, 'GCZ_Error_mm'])} & {f2(t.loc[k, 'GCZ_RL_Error_mm'])} & "  # noqa: E731
                        f"{neg(t.loc[k, 'Error_Difference_mm'])} & {int(t.loc[k, 'improved'])} & {int(t.loc[k, 'harmful'])} & "
                        f"{int(t.loc[k, 'unchanged'])} \\\\")
    return ([row(E, s) for s in ("consistent", "questionable", "inconsistent with expert convention")] + ["\\midrule"]
            + [row(PL, c) for c in CLASSES])


def rows_sld_env():
    c22 = pd.read_csv(EXT / "c22_sld_expert_annotated" / "summary.csv").set_index("run")
    old, new = "stored primary SLD (outside Slicer, VMTK substitute)", "SLD [slicer_vmtk, released]"
    rows = [f"{c} & {n(c22.loc[old, f'mae_{c}'])} & {n(c22.loc[new, f'mae_{c}'])} & {n(c22.loc[new, f'mae_{c}'] - c22.loc[old, f'mae_{c}'])} \\\\"
            for c in CLASSES]
    a, b = c22.loc[old, "macro_mae_mm"], c22.loc[new, "macro_mae_mm"]
    return rows + ["\\midrule", f"Macro mean & {n(a)} & {n(b)} & {n(b - a)} \\\\"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with manuscript/tables instead of writing")
    ap.add_argument("--out", type=Path, default=TABLES, help="output folder (default manuscript/tables)")
    a = ap.parse_args()
    S = json.loads((CF / "subject_statistics" / "summary.json").read_text())
    out = {"tab_s_subject_uncertainty.tex": rows_subject_uncertainty(S), "tab_s_loso_sensitivity.tex": rows_loso_sensitivity(S),
           "tab_s_registration_diff.tex": rows_registration_diff(), "tab_s_qc_counts.tex": rows_qc_counts(),
           "tab_s_error_qc.tex": rows_error_qc(), "tab_s_sld_env.tex": rows_sld_env()}
    bad = []
    for name, rows in out.items():
        text = "\n".join(rows) + "\n"
        if a.check:
            ok = (TABLES / name).read_text(encoding="utf-8").replace("\r\n", "\n") == text
            print(f"{'identical' if ok else 'DIFFERENT'}  {name}")
            bad += [] if ok else [name]
        else:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / name).write_text(text, encoding="utf-8")
            print("written", a.out / name)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
