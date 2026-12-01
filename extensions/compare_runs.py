"""Compare two run folders of run_loso2.py (e.g. seed0 and its independent rerun seed0_repro): identity of the content of the output
tables (decompressed for .gz), largest coordinate difference of the predicted points, identity of the selections. Writes
outputs/<b>_comparison.json.  Usage: python compare_runs.py seed0 seed0_repro"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys

import numpy as np
import pandas as pd

import gczrl2 as g2

OUTR = g2.OUT2
FILES = ["predictions_expert_annotated.csv", "experimental_predictions.csv", "selection.csv", "inner_grid.csv.gz"]


def main(a, b):
    res = {"run_a": a, "run_b": b, "files": {}}
    max_diff = 0.0
    for f in FILES:
        pa, pb = OUTR / a / f, OUTR / b / f
        raw = (lambda q: gzip.open(q).read()) if f.endswith(".gz") else (lambda q: q.read_bytes())   # .gz: content, not the header timestamp
        same = hashlib.sha256(raw(pa)).hexdigest() == hashlib.sha256(raw(pb)).hexdigest()
        da, db = pd.read_csv(pa), pd.read_csv(pb)
        num = [c for c in da.select_dtypes("number").columns if c in db.columns]
        d = float(np.nanmax(np.abs(da[num].to_numpy(float) - db[num].to_numpy(float)))) if len(da) == len(db) and num else float("nan")
        if f.endswith("predictions.csv") or f.startswith("predictions"):
            xyz = [c for c in num if c.lower().endswith(("x", "y", "z")) or c.lower() in ("x_mm", "y_mm", "z_mm")]
            if xyz:
                max_diff = max(max_diff, float(np.nanmax(np.abs(da[xyz].to_numpy(float) - db[xyz].to_numpy(float)))))
        res["files"][f] = {"content_identical": same, "rows": [len(da), len(db)], "max_abs_numeric_diff": d}
    sa, sb = pd.read_csv(OUTR / a / "selection.csv"), pd.read_csv(OUTR / b / "selection.csv")
    key = ["fold", "family", "ligament", "config", "kappa", "alpha"]
    res["selection_identical"] = bool(sa[key].equals(sb[key]))
    res["files_compared"] = len(FILES)
    res["identical_files"] = sum(v["content_identical"] for v in res["files"].values())
    res["max_abs_diff_mm"] = max_diff
    (OUTR / f"{b}_comparison.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
