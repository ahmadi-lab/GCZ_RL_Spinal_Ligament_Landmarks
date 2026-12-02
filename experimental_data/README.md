# GCZ-RL Experimental Dataset — primary evaluation files

This package contains the **69-point v1 evaluation reference** and the associated predictions, metrics, and evaluator for the Experimental Dataset reported in the manuscript. Coordinates are in millimetres, LPS convention.

The reference in `reference/reference_revised.csv` is the frozen reference used to compute the included results. `reference/reference_69_points_simple.csv` contains the same 69 positions with fewer columns. These are ANSYS-derived candidate attachment locations on reconstructed vertebral surfaces; they are not independently established clinical ground truth. See `reference/audit.json` for recorded source/provenance and geometric audit information.

## Included
- `reference/`: primary v1 candidate reference, simple coordinate view, source/geometric audit.
- `predictions/predictions_three_folds.csv`: GCZ, GCZ-projection, and GCZ-RL outputs for three frozen subject-held-out model folds.
- `predictions/atlas_diagnostics.csv`: registration/atlas diagnostics for the reported run.
- `metrics/`: all main-run stored scores and paired distances, including their reference fingerprint.
- `code/metrics.py` and `recompute_results.py`: code to recompute the main summary.
- `SHA256SUMS.txt`: checksums of all included content files.

## Excluded from this compact primary package
- Version 2/exploratory landmarks and scores: **not the primary evaluation reference**.
- ICP seed-offset runs: supplementary sensitivity-analysis data, separate from the main evaluation; retain the original full archive if that analysis needs independent reproduction.
- No newer expert-proximity review proposals are included. No reference coordinates or reported results were altered in preparing this package.

## Reproduce
Run `python recompute_results.py` from the extracted folder (requires NumPy, pandas, SciPy). The stored three-fold main-run summary reports GCZ approximately 5.28 mm and GCZ-RL approximately 5.70 mm macro MAE.

## Sharing and geometry
The ANSYS model geometry and attachment information originate with a collaborating group. Share further only with permission of the model owners. The five STL outer surfaces are not included in this package; this archive reproduces **scoring given predictions**, not the complete prediction pipeline.
