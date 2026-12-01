# Extension experiments of the residual correction (archived; negative result)

Code of Supplementary Section S22. It tests whether the residual correction of GCZ-RL can be improved under the
nested protocol of the primary evaluation. The answer is no, and **GCZ-RL, unchanged, is the method of the paper**.
The code is released so that the negative result can be checked.

**Internal label.** In this code and its outputs, the combination defined by the pre-specified adoption rule carries the
label `GCZ-RL2` (it is recorded in `outputs/protocol.json`, which was written before any outer result, and in every
output file, so it is kept for traceability). It is not a proposed method. The manuscript calls it the pre-specified
combination; the single dimensions are ablations.

## What is varied

Each dimension is a configuration of the GCZ-RL correction; everything else (GCZ zones, ICP atlas transfer, correction
radius, projection with side lock for ITL and CL, blend grid) is GCZ-RL unchanged.

| Dimension | GCZ-RL | Alternatives |
|---|---|---|
| Features | 36 GCZ-RL features (F0) | F1 = F0 + 19 multi-scale surface descriptors (`geom_features.py`: quadric curvature, shape index, curvedness, PCA shape, protrusion at 2.5 and 5 mm, oriented normal) + position inside the zone box (3) |
| Estimator | Extra Trees ET-1 to ET-4 | random forest, gradient boosting, MLP (64, 32) |
| Scope | one joint model, class one-hot | one model per class |
| Gating | none | correction × 1 / (1 + (σ/κ)²), σ = spread of the tree predictions, κ ∈ {1, 2, 4} mm |
| Augmentation | none | one rotated copy (≤ 4° per axis) of every training vertebra |

## Protocol

- Outer: leave-one-subject-out over S01–S03 (14 lumbar vertebrae), the folds of `part2_patient_loso_14`.
- Inner: leave-one-subject-out on the two training subjects, exactly as GCZ-RL; every choice (configuration, κ, blend
  weight, per class) is made there.
- `protocol.py` writes `outputs/protocol.json` before any outer result. It fixes the configurations, the families, and the
  adoption rule of GCZ-RL2: per class and fold, the best configuration overall is adopted only if its inner MAE is at
  least 2% below that of the best GCZ-RL configuration; otherwise GCZ-RL is kept.
- The Experimental Dataset (`external/`) is predicted once by the frozen fold models of every run; it is never used for a
  choice.
- Five seed offsets (0 = the published random states; 1–4 shift the random states of regressors and augmentation).

## Commands (from this folder; Python 3.11, `requirements.txt` of the repository)

Prerequisites: `python scripts/fetch_data.py` and `python part2_patient_loso_14/run_part2.py` (fold models, GCZ
checkpoints); for the Experimental Dataset also the outputs of `external/` (`b01_revised`, `a06_predict`, `c07_sld_steps`).

```bash
python protocol.py                       # before any outer result
python test_repro.py                     # the GCZ-RL family reproduces the published selection and points (< 1e-13 mm)
for k in 0 1 2 3 4; do python run_loso2.py --seed-offset $k --tag seed$k; done      # ~10 min each on 8 cores
python compare_runs.py seed0 seed0_repro # after a second run of offset 0 with --tag seed0_repro
python evaluate_loso2.py seed0 seed1 seed2 seed3 seed4
for k in 0 1 2 3 4; do python evaluate_experimental2.py seed$k; done
python diagnose.py outputs/seed0/predictions_expert_annotated.csv GCZ-RL A outputs/diagnosis/expert_annotated_gczrl_seed0_per_landmark.csv
python diagnose.py outputs/seed0/predictions_expert_annotated.csv GCZ-RL2 A outputs/diagnosis/expert_annotated_gczrl2_seed0_per_landmark.csv
python diagnose.py outputs/seed0/experimental_predictions.csv GCZ-RL B outputs/diagnosis/experimental_gczrl_seed0_per_landmark.csv
python diagnose.py outputs/seed0/experimental_predictions.csv GCZ-RL2 B outputs/diagnosis/experimental_gczrl2_seed0_per_landmark.csv
python feature_stability.py
python diag_figure.py outputs/diagnosis/expert_annotated_gczrl_seed0_per_landmark.csv outputs/diagnosis/expert_annotated_gczrl2_seed0_per_landmark.csv \
       outputs/diagnosis/experimental_gczrl_seed0_per_landmark.csv outputs/diagnosis/experimental_gczrl2_seed0_per_landmark.csv
python figures2.py seed0 summary_seed0_seed1_seed2_seed3_seed4   # fig_s_extensions (Supplementary Fig. S3) and two archive figures
python tables2.py seed0 summary_seed0_seed1_seed2_seed3_seed4    # Supplementary Tables S14-S16 -> manuscript/tables
python fill_results_text.py              # text_numbers.json: every number of Supplementary S22 and Section 4.7, from the outputs
```

Paths: `GCZRL_REPO` (repository root), `GCZRL_RAW_ROOT` (data, default `dataset/raw`), `GCZRL_EXT_OUT` (outputs of
`external/`), `GCZRL_EXTENSIONS_OUT` (default `extensions/outputs`), `GCZRL_MS` (manuscript folder for the generated tables).

## Outputs (`outputs/<tag>/`, not committed)

`inner_grid.csv.gz` (every inner result), `selection.csv` (choice per family, class, and fold),
`predictions_expert_annotated.csv` and `experimental_predictions.csv` (with GCZ point, correction, σ, and weight),
`models/` (selected fold models), `run_record.json`, `run_log.txt`; summaries in `outputs/summary_*`, per-landmark
analysis in `outputs/diagnosis`, figures in `outputs/figures`.
