# Validation of the primary evaluation (round of 27 November 2026)

This round audits and extends the validation of the primary leave-one-subject-out evaluation. GCZ-RL, its folds, the expert
reference annotations, the Experimental Dataset references, and the matching rule are unchanged; no model is trained, tuned, or
selected on these analyses. Manuscript: Section 3.10 (paragraph "Validation and sensitivity analyses"), Section 4.4 ("Validation
and sensitivity of the primary evaluation"), the Discussion paragraph "Robustness and generalization", and Supplementary
Section S28.

## Commands

Run from the repository root with the raw data in place (`python scripts/fetch_data.py`, or `GCZRL_RAW_ROOT` pointing to it).
The SLD recomputation (the earlier run outside Slicer) additionally needs `python scripts/fetch_spinelib.py`; the SLD of the
paper is the run in 3D Slicer ([SLD_SLICER.md](SLD_SLICER.md)).

```bash
python paper/validation_sensitivity.py audit                       # fold isolation from the saved artifacts (34 checks)
python paper/validation_sensitivity.py ligaments                   # point-level errors per class, subject x class, cases, failures
python paper/validation_sensitivity.py stats                       # subject-level paired comparison per class
python paper/validation_sensitivity.py sld                         # earlier SLD run outside Slicer recomputed vs its archive
python paper/validation_sensitivity.py et_seeds 0 1 2 3 4 5 6 7 8 9    # Extra Trees random states (archived registrations)
python paper/validation_sensitivity.py atlas                       # every admissible atlas for every held-out vertebra
python paper/validation_sensitivity.py icp_seeds 0 1 2 3 4 5 6 7 8 9   # full-ICP seed with the archived atlas
python paper/validation_sensitivity.py mesh                        # seven predefined perturbations of the held-out mesh
python paper/validation_sensitivity.py zones                       # calibrated-zone sizes and fallbacks, VTK vs STL file
python paper/validation_sensitivity.py mesh_pose                   # pose of the full ICP on every perturbed mesh vs the original mesh
python paper/validation_sensitivity.py summary                     # summary tables of all modes
python paper/validation_inventory.py                               # inventory of the validation experiments
python paper/validation_tables.py                                  # LaTeX rows of the new tables
python paper/validation_figures.py                                 # fig_validation_classes, fig_validation_sensitivity
python paper/check_validation.py                                   # independent check of every number in the manuscript
```

`et_seeds` compares offsets 0-4 with the GCZ-RL predictions of the extension experiments when `GCZRL_EXTENSIONS_OUT` points to
their outputs (`extensions/outputs`, not committed). `check_validation.py` reads the manuscript from `GCZRL_MS_DIR` and the build
scripts from `GCZRL_MS_TOOLS`.

Run times on the development laptop (8 logical cores, several analyses in parallel): audit 22 s, ligaments < 1 min, stats 37 s,
sld 9 min, et_seeds about 5-6 min per offset, atlas 17 min, icp_seeds about 1.5 min per offset, mesh 41 min, zones 18 s,
mesh_pose 13 min, summary and tables seconds.

## Types of result

| Type | Meaning | Analyses |
|---|---|---|
| A | archived registrations; inner model selection, training, and prediction repeated | `et_seeds` |
| T | test-time recomputation of the registration of each held-out vertebra; saved fold models applied, nothing refitted | `atlas`, `icp_seeds`, `mesh` |
| C | complete recomputation of all registrations with retrained models | `paper/icp_seed_sensitivity.py` (reused, 27 and 29 October 2026) |

Offset 0 of `et_seeds` and of `icp_seeds`, and the archived-atlas entries of `atlas`, reproduce the archived predictions of the
primary evaluation (largest deviation 6e-14 mm, from the text representation of the saved CSV files).

## Outputs (`paper/outputs/validation/`)

| File | Content |
|---|---|
| `fold_audit.csv` | 34 fold-isolation checks |
| `primary_point_errors.csv` | every matched pair of GCZ, GCZ-RL, SLD (method, subject, case, class, indices, error) |
| `primary_case_class_metrics.csv` | 294 vertebra-class rows (98 per method) with all metrics of `code/ligament/metrics.py` |
| `primary_per_class.csv`, `primary_per_subject_class.csv`, `primary_per_subject.csv` | class, subject-by-class, subject summaries (MAE, median, quartiles, Pass@5, counts) |
| `primary_class_consistency.csv`, `class_subject_statistics.csv` | subject-level consistency and statistics per class |
| `primary_case_comparison.csv`, `primary_failure_cases.csv`, `primary_case_summary.json` | case-level comparison, deteriorations, ten largest errors |
| `recomputed_registrations_per_class.csv` | the same per class for the complete recomputation (secondary) |
| `sld_recomputed.json`, `sld_recomputed_predictions.csv` | earlier SLD run outside Slicer (VMTK substitute) recomputed from the meshes |
| `et_seed_<k>.csv`, `et_seed_<k>_case_class.csv`, `et_seed_<k>_predictions.csv.gz`, `et_seeds.csv` | Extra Trees random states |
| `atlas_sweep_case_class.csv`, `atlas_sweep_predictions.csv.gz`, `atlas_sweep_vertebra.csv`, `atlas_sweep_per_vertebra.csv`, `atlas_sweep_random_assignment_draws.csv`, `atlas_sweep_summary.json`, `atlas_sweep_check.json` | all-atlas sweep |
| `icp_seed_fixed_atlas_<k>.csv`, `icp_seed_fixed_atlas_<k>_case_class.csv`, `icp_seeds_fixed_atlas.csv` | full-ICP seeds |
| `mesh_sensitivity_case_class.csv`, `mesh_sensitivity_summary.csv` | mesh perturbations |
| `mesh_registration_pose.csv` | pose of the full ICP (archived atlas) on every perturbed mesh vs the original mesh: rotation, translation, mean atlas displacement, residuals |
| `zone_counts.csv` | vertex entries and distinct vertices in the calibrated zone of every class and held-out vertebra (VTK and STL file), fallback level, selection and projection region sizes |
| `projection_ablation_by_subject.csv` | component analysis per subject (reused outputs) |
| `sensitivity_summary.csv`, `sensitivity_summary.json` | all families |
| `validation_inventory.csv` | status of every validation experiment and action of this round |
| `claim_check.csv` | independent check of every manuscript number |
| `tables/`, `figures/` | LaTeX rows and the two figures (PDF, SVG, PNG) |
