"""Write every table that is typed in the manuscript source as a file generated from the code outputs.

Most tables of the paper are written by the code into manuscript/tables/*.tex and included by the manuscript. A few are typed
directly in manuscript/main.tex or supplementary.tex. This script rebuilds each of them from the output files, with the rounding
of the manuscript, and writes paper/outputs/typed_tables/<item>_<label>.csv (one row per table row) and .tex (the LaTeX rows,
best values in bold as in the manuscript). It then compares every generated row with the row printed in the manuscript.

  Tables 1-5, 8, 9, 31, 32 and Supplementary Tables S2, S4, S5: rebuilt by paper/check_tables.py (expected_tables), from the
      outputs of Part 1, Part 2, the original notebook, and paper/table3_regressor_comparison.py.
  Supplementary Tables S33-S35: rebuilt from external/outputs/c30_experimental_numbers/numbers.json (external/c28-c30); skipped
      with a message when the Experimental Dataset was not run (its inputs are not redistributed).

Usage: python paper/typed_tables.py          exit code 1 if a generated row differs from the manuscript
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "paper"))
import check_tables as ct  # noqa: E402

OUT = REPO / "paper" / "outputs" / "typed_tables"
NUM = REPO / "external" / "outputs" / "c30_experimental_numbers" / "numbers.json"
CLASSES = ["ALL", "PLL", "LF", "ISL", "SSL", "ITL", "CL"]


def item_names():
    """Label -> item name of the final manuscript (Table 4, Table S2, ...), from docs/PAPER_MAP.csv."""
    rows = csv.DictReader(open(REPO / "docs" / "PAPER_MAP.csv", encoding="utf-8"))
    return {r["Label"].strip("`"): r["Item"].replace(" ", "") for r in rows}


def f(x, d=2):
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s.replace("-", "$-$")


def experimental_tables(N):
    """Rows of Supplementary Tables S33-S35 (same construction as the manuscript build)."""
    R, E = N["runs"]["reported"], N["runs"]["earlier"]
    e, ee, a = R["stages"]["Experimental"], E["stages"]["Experimental"], R["stages"]["Expert-Annotated"]
    m, me, ma = R["matching"]["Experimental"], E["matching"]["Experimental"], R["matching"]["Expert-Annotated"]
    fr, fe = R["features"], E["features"]
    q = [("Points (three folds)", lambda s, mm, ff, ea: f(s["points"], 0)),
         ("Class--fold selections with blend weight 0 (of 21)", lambda s, mm, ff, ea: f(s["classes_x_folds_alpha0"], 0)),
         ("Points with blend weight 0 (\\%)", lambda s, mm, ff, ea: f(s["points_alpha0_pct"], 1)),
         ("Predicted correction, median / 90th percentile (mm)", lambda s, mm, ff, ea: f"{f(s['dp_median_mm'])} / {f(s['dp_p90_mm'])}"),
         ("Corrections reaching the bound (\\%)", lambda s, mm, ff, ea: f(s["clipped_pct"], 1)),
         ("Returned to the GCZ vertex by the projection, blend weight $>0$ (\\%)", lambda s, mm, ff, ea: f(s["proj1_snapback_pct_alpha_pos"], 1)),
         ("Share of the correction kept by the projection, median", lambda s, mm, ff, ea: f(s["proj1_retained_median_alpha_pos"])),
         ("Points unchanged by GCZ-RL (\\%)", lambda s, mm, ff, ea: f(s["final_unchanged_pct"], 1)),
         ("Displacement GCZ to GCZ-RL, mean / 90th percentile (mm)", lambda s, mm, ff, ea: f"{f(s['final_mean_mm'])} / {f(s['final_p90_mm'])}"),
         ("Points scored (Hungarian-paired with a reference point, \\%)", lambda s, mm, ff, ea: f(s["paired_pct"], 1)),
         ("Changed points that are scored (\\%)", lambda s, mm, ff, ea: f(mm["changed_points_matched_pct"], 1)),
         ("Displacement required by the reference, scored pairs, median (mm)", lambda s, mm, ff, ea: f(s["target_median_paired_mm"])),
         ("Correction toward the reference, scored pairs (\\%)", lambda s, mm, ff, ea: f(s["cos_dpc_target_pos_pct_paired"], 1)),
         ("Cosine of predicted and required displacement, median", lambda s, mm, ff, ea: f(s["cos_dpc_target_median_paired"])),
         ("Region vertex count outside the training range (\\%)",
          lambda s, mm, ff, ea: f(ff["zone_vertex_count"]["outside_ea_pct" if ea else "outside_exp_pct"], 1)),
         ("Neighbourhood curvature outside the training range (\\%)",
          lambda s, mm, ff, ea: f(ff["curvature"]["outside_ea_pct" if ea else "outside_exp_pct"], 1)),
         ("Mesh spacing, median (mm)", lambda s, mm, ff, ea: f(s["mesh_spacing_median_mm"]))]
    s33 = {name: [fn(e, m, fr, False), fn(ee, me, fe, False), fn(a, ma, fr, True)] for name, fn in q}
    pr, pe, z = R["per_class"], E["per_class"], R["ref_to_zone_median_mm"]
    s34 = {c: [f(pr["GCZ"][c]), f(pr["GCZ-RL"][c]), f(pe["GCZ"][c]), f(pe["GCZ-RL"][c]), f(z[c])] for c in CLASSES}
    s34["Macro mean"] = [f(R["macro"]["GCZ"]), f(R["macro"]["GCZ-RL"]), f(E["macro"]["GCZ"]), f(E["macro"]["GCZ-RL"]), "--"]
    qr, qe = R["qc"], E["qc"]
    names = [("all (69)", "All candidates"), ("consistent", "Consistent"), ("consistent + questionable", "Consistent or questionable"),
             ("inconsistent with expert convention", "Inconsistent with the expert convention")]
    s35 = {lab: [str(qr[k + "|GCZ"]["points"]), str(qr[k + "|GCZ"]["classes"]), f(qr[k + "|GCZ"]["macro"]), f(qr[k + "|GCZ-RL"]["macro"]),
                 f(qe[k + "|GCZ"]["macro"]), f(qe[k + "|GCZ-RL"]["macro"])] for k, lab in names}
    return {"tab:s_gczrl_replay": ("supp", s33, []), "tab:s_input_format": ("supp", s34, []), "tab:s_qc_metric": ("supp", s35, [])}


def tex_rows(rows, groups):
    out = []
    for r, cells in rows.items():
        cells = ["" if c is None else c for c in cells]
        bold = ct.best(cells, groups) if groups else set()
        out.append(" & ".join([r] + [f"\\textbf{{{c}}}" if k in bold else c for k, c in enumerate(cells)]) + " \\\\")
    return "\n".join(out) + "\n"


def generate(verbose=True):
    """Write every typed table; return {label: (rows identical to the manuscript, csv path)}."""
    OUT.mkdir(parents=True, exist_ok=True)
    names = item_names()
    tables, _ = ct.expected_tables()
    if NUM.exists():
        tables.update(experimental_tables(json.loads(NUM.read_text(encoding="utf-8"))))
    elif verbose:
        print(f"SKIP Supplementary Tables S33-S35: {NUM.relative_to(REPO)} not found (run the Experimental Dataset scripts)")
    result = {}
    for label, (where, rows, groups) in tables.items():
        bad_rows = 0
        stem = f"{names.get(label, label)}_{label.split(':')[1]}"
        width = max(len(c) for c in rows.values())
        with open(OUT / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["row"] + [f"col{k + 1}" for k in range(width)])
            for r, cells in rows.items():
                w.writerow([r] + ["" if c is None else c for c in cells])
        (OUT / f"{stem}.tex").write_text(tex_rows(rows, groups), encoding="utf-8")
        printed = ct.printed(ct.MAIN if f"\\label{{{label}}}" in ct.MAIN else ct.SUPP, label)
        for r, cells in rows.items():
            got = printed.get(ct.clean(r))          # the manuscript rows are read with ct.clean (\%, $-$, bold removed)
            ok = got is not None and all(c is None or (k < len(got[0]) and got[0][k] == ct.clean(c)) for k, c in enumerate(cells))
            if not ok:
                bad_rows += 1
                if verbose:
                    print(f"DIFFERS  {names.get(label, label)} ({label}), row {r}: manuscript {got[0] if got else '(row missing)'}, code {cells}")
        result[label] = (bad_rows == 0, len(rows), OUT / f"{stem}.csv")
        if verbose:
            print(f"[{names.get(label, label)}] {label}: {len(rows)} rows -> {OUT.relative_to(REPO).as_posix()}/{stem}.csv, .tex")
    return result


def main():
    res = generate()
    n = sum(v[1] for v in res.values())
    good = sum(v[1] for v in res.values() if v[0])
    print(f"{len(res)} typed tables written; {sum(v[0] for v in res.values())}/{len(res)} identical to the manuscript "
          f"({good}/{n} rows in tables without any difference)")
    sys.exit(0 if all(v[0] for v in res.values()) else 1)


if __name__ == "__main__":
    main()
