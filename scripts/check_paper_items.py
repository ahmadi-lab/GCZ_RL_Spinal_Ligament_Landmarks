"""For every figure and table of the paper: was it produced by this run, and is it identical to the manuscript?

Run after REPRODUCE_PAPER.ps1 (or RUN_ALL.ps1) in a clone of the repository:

    python scripts/check_paper_items.py

It reads docs/PAPER_MAP.csv (97 items) and, for every item:

  figure or table file (manuscript/figs, supplementary_figs, tables)
      produced    the file was rewritten by the run (modified after the start time that REPRODUCE_PAPER.ps1
                  records in logs/reproduce_start.txt)
      identical   its content equals the committed manuscript file: same bytes, same text apart from line
                  endings, or (PNG and PDF) fewer than 0.2 % of the pixels differ (scripts/compare_outputs.py)
  table typed in the manuscript source
      rebuilt from the outputs by paper/typed_tables.py into paper/outputs/typed_tables/, and every row
      compared with the row printed in the manuscript
  drawn schematic
      an illustration drawn for the original manuscript; it plots no data, so no script produces it

Writes logs/paper_items_report.csv and logs/paper_items_report.md. Exit code 1 if any item with data was
not produced by the run or differs from the manuscript.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "paper"))
import compare_outputs as co  # noqa: E402

MS = ROOT / "manuscript"
LOGS = ROOT / "logs"


def find(name):
    for d in ("figs", "supplementary_figs", "tables", ""):
        p = MS / d / name
        if p.is_file():
            return p
    return None


def same_as_paper(p):
    rel = p.relative_to(ROOT).as_posix()
    old, new = co.committed(rel), p.read_bytes()
    if not old:
        return False, "not in the repository"
    if old == new or old.replace(b"\r\n", b"\n") == new.replace(b"\r\n", b"\n"):
        return True, "identical"
    kind, why = co.classify(rel)
    return kind in ("same data", "rendering noise"), f"{kind}: {why}"


def main():
    start_file = LOGS / "reproduce_start.txt"
    start = float(start_file.read_text().split()[0]) if start_file.exists() else None
    import typed_tables
    typed = typed_tables.generate(verbose=False)
    rows, problems = [], 0
    for r in csv.DictReader(open(ROOT / "docs" / "PAPER_MAP.csv", encoding="utf-8")):
        label = r["Label"].strip("`")
        files = [f.strip() for f in r["Files"].replace(",", ";").split(";") if f.strip()]
        out = {"Document": r["Document"], "Item": r["Item"], "Label": label, "Script": r["Generating script"], "Files": "; ".join(files)}
        if "drawn schematic" in r["Note"]:
            out.update(Status="DRAWN", Detail="illustration drawn for the original manuscript; no data plotted, no script")
        elif not files:
            if label in typed:
                ok, n, path = typed[label]
                out.update(Status="OK" if ok else "DIFFERS", Script="paper/typed_tables.py",
                           Detail=f"typed table rebuilt from the outputs ({n} rows) -> {path.relative_to(ROOT).as_posix()}"
                           + ("" if ok else "; a row differs from the manuscript"))
            else:
                out.update(Status="NOT RUN", Detail="typed table; its outputs are missing (Experimental Dataset not run?)")
        else:
            details, ok_all, produced_all = [], True, True
            for f in files:
                p = find(f)
                if p is None:
                    details.append(f"{f}: not found")
                    ok_all = False
                    continue
                produced = start is None or p.stat().st_mtime >= start
                same, why = same_as_paper(p)
                produced_all &= produced
                ok_all &= same
                details.append(f"{f}: {'produced by this run' if produced else 'NOT rewritten by this run'}, {why}")
            out.update(Status="OK" if ok_all and produced_all else ("NOT RUN" if ok_all else "DIFFERS"), Detail=" | ".join(details))
        problems += out["Status"] in ("DIFFERS", "NOT RUN")
        rows.append(out)

    LOGS.mkdir(exist_ok=True)
    keys = ["Document", "Item", "Label", "Status", "Script", "Files", "Detail"]
    with open(LOGS / "paper_items_report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    count = {s: sum(x["Status"] == s for x in rows) for s in ("OK", "DRAWN", "NOT RUN", "DIFFERS")}
    md = ["# Paper items reproduced by this run", "",
          f"{len(rows)} items: {count['OK']} produced by the code and identical to the manuscript, {count['DRAWN']} drawn schematics "
          f"(no data, no script), {count['NOT RUN']} not produced by this run, {count['DIFFERS']} different from the manuscript.", "",
          "| Item | Label | Status | Script | Detail |", "|---|---|---|---|---|"]
    md += [f"| {x['Document'][:4]}. {x['Item']} | `{x['Label']}` | {x['Status']} | {x['Script']} | {x['Detail']} |" for x in rows]
    (LOGS / "paper_items_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for x in rows:
        if x["Status"] in ("DIFFERS", "NOT RUN"):
            print(f"{x['Status']:8s} {x['Document'][:4]}. {x['Item']}: {x['Detail']}")
    print(md[2])
    print(f"report: {(LOGS / 'paper_items_report.md').relative_to(ROOT).as_posix()}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
