# Paper item → script → output

Numbering in the first two tables follows the manuscript of 28 October 2026; the final submission renumbers
some items, and `docs/LABEL_CONCORDANCE.csv` gives the final number of every table, figure, and section label.
The section "Final submission" at the end uses the final numbering. Abbreviations: `P1` =
`part1_dissertation_57`, `P2` = `part2_patient_loso_14`, `NB` =
`P1/original_notebook` (the original analysis notebook, executed unchanged by
`run_original_notebook.py`), `REV` = `paper/outputs/revision`.

## Main text

| Item | Content | Script | Output |
|---|---|---|---|
| Table 1 | Dataset and study design | `P1/run_part1.py`; cohort in `P2/run_part2.py` | `P1/outputs/table_4_1_dataset.csv`, `dataset/split_manifest_57.csv` |
| Table 2 | Alignment quality | `paper/make_paper_numbers.py` (primary); `NB` cell 34 (development) | `paper/outputs/paper_numbers.json` → `atlas_residual_mm`; `NB/outputs/tables/table_2_alignment_per_case.csv` |
| Table 3 | Calibration regressor comparison | `paper/table3_regressor_comparison.py` | `paper/outputs/table3_rows_fixed_ctx.csv` |
| Table 4 | Primary LOSO, per ligament | `P2/run_part2.py`, `paper/make_paper_numbers.py` | `P2/outputs/table_P2_3_per_ligament.csv` (MAE); `paper/outputs/table4_primary_per_ligament.csv` (Pass@5 averaged over cases) |
| Table 5 | Primary LOSO, per subject | `P2/run_part2.py` | `P2/outputs/table_P2_4_per_subject.csv`, `table_P2_1_folds.csv` |
| Table 6 | Primary comparison, matched-pair and matching-independent metrics | `paper/make_paper_numbers.py`, `paper/revision_tables.py` | `paper/outputs/paper_numbers.json` |
| Table 7 | Component ablation | `paper/revision_analyses.py ablation` | `REV/table_ablation_components.csv`, `REV/ablation_per_case.csv` |
| Table 8 | Candidate-region coverage and compactness | `paper/revision_analyses.py compactness` | `REV/table_region_compactness.csv`, `REV/region_compactness_per_vertebra.csv` |
| Table 9 | Development analysis | `P1/run_part1.py` | `P1/outputs/table_4_4_heldout_results.csv` |
| Fig. 1 | GCZ-RL workflow (original drawing) | — (drawn) | manuscript source `figs/fig_gcz_pipeline_benchmark_style4.png` |
| Fig. 2 | Preprocessing; panel D midplane positions | `NB` cells 21–24 | figure only |
| Fig. 3 | Threshold calibration and candidate regions (original drawing) | — (drawn) | `figs/fig_threshold_candidate_combined1.png` |
| Fig. 4 | Atlas-to-target prediction workflow (original) | — | `figs/fig_prediction_pipeline.png` |
| Fig. 5 | Geometry-constrained correction (original drawing) | — (drawn) | `figs/gcz_residual_learning_framework.png` |
| Fig. 6 | Primary evaluation by held-out subject and vertebra | `paper/figures_main.py` `fig5` | `paper/outputs/figures/fig5_patient_level.{pdf,svg,png}` |
| Fig. 7 | GCZ and GCZ-RL on S03 L4 with magnified close-ups of the applied correction; per-class errors of GCZ, GCZ-RL, SLD | `paper/figures_anatomy.py fig_qualitative_insets` | `paper/outputs/figures/fig_qualitative_insets.{pdf,png}`, checks in `anatomy_checks.json` |
| Fig. 7 and Fig. S7 captions | Errors on S03 L4 (3.263 / 1.972 / 2.771 mm), rank 5 of 14; check that the drawn points are the saved predictions | `paper/check_fig6.py` | `paper/outputs/fig6_check_S03_L4.csv`, `fig6_vertebra_ranking.csv` |
| Fig. 8 | Expert attachment footprints, expert annotations, GCZ-RL landmarks; ALL and PLL margin close-ups (S03 L4); the calibrated search regions are in Fig. S8 | `paper/figures_anatomy.py fig_regions_margins` | `paper/outputs/figures/fig_regions_margins.{pdf,png}` (the earlier 3 × 7 grid stays in `paper/outputs/region_verification/`) |
| Fig. 9 | Component analyses (ablation, compactness, importance, atlas) | `paper/figures_main.py` `fig7` | `paper/outputs/figures/fig7_components.{pdf,svg,png}` |
| Fig. 10 | Ten-seed ICP sensitivity | `paper/figures_main.py` `fig8` | `paper/outputs/figures/fig8_icp_seeds.{pdf,svg,png}` |
| Fig. 11 | Development analysis chart (design of the original) | `paper/fig11_development.py` (values of Table 9) | `paper/outputs/figures/fig11_development_results.{pdf,png}`; the original image `figs/fig_literature_comparison_clean2.png` is kept |
| Graphical abstract | — | `paper/graphical_abstract.py` | `paper/outputs/graphical_abstract.{png,pdf}` |

Table rows of Tables 6–8 and S10–S14 are written by `paper/revision_tables.py` into
`manuscript/tables/`; those of Tables S15–S18 by `reproducibility_check.py`, `icp_seed_sensitivity.py summary`,
`region_verification.py`, and `itl_trace.py`, copied by `paper/build_manuscript_assets.py`. The LaTeX source
reads them. `paper/check_text_numbers.py` checks the numbers that the revision added to the captions and
to Sections 4.3–4.4 and S13–S19 against the regenerated outputs. After a full run
(`RUN_ALL.ps1` or `run_all.sh`), `scripts/compare_outputs.py` compares every regenerated output
with its committed version.

### Numbers in the text

| Section | Numbers | Source |
|---|---|---|
| Sec. 4.3 | statistics (Wilcoxon, cluster bootstrap), 13/14 vertebrae, ITL errors | `paper/outputs/paper_numbers.json` |
| Sec. 4.3 | leakage test (424 points; 412 with recomputed ICP) | `P2/outputs/table_P2_5_leakage_test.json` (archived original run, 424), `P2/outputs/table_P2_5_leakage_test_recomputed.json` (written by `run_leakage_test.py` in the current environment; 412 here) |
| Sec. 4.3 | selected α and models | `P2/outputs/table_P2_6_selected_models.csv` |
| Sec. 4.4 | ablation, GCZ-RL vs GCZ with projection, side-constraint re-run, compactness, interpretability, atlas | `REV/revision_numbers.json` |
| Sec. 4.5 | GCZ input of GCZ-RL (3.704 mm, 80.8 %) | `paper_numbers.json` → `dev_GCZ_input_to_GCZRL` |

`paper/make_paper_numbers.py` compares every value listed in `paper/expected_values.json`
with the regenerated value, and exits with an error if any differs.
`paper/reproducibility_check.py` compares 68 main claims with the regenerated outputs
(Supplementary Table S15).

## Supplementary material

| Item | Script | Output |
|---|---|---|
| Table S1 (features) | `code/ligament/gczrl.py` `point_features`, `_zone_features` | — |
| Tables S2–S3 | `paper/make_paper_numbers.py` | `paper/outputs/table_S2_S3_point_accounting_and_matching_independent.csv` |
| Table S4 | `paper/make_paper_numbers.py` | `paper/outputs/table_S4_candidate_region_feasibility.csv` |
| Table S5 (settings) | constants in `code/ligament/gcz.py`, `gczrl.py`, `sld_official.py` | — |
| Table S6 (regressor correction) | `paper/table3_regressor_comparison.py` | `paper/outputs/table3_{as_published,rows_fixed,rows_fixed_ctx}.csv` |
| Tables S7–S8, Figs. S1–S2 (matching diagnostic) | `NB` cells 36–41 | `NB/outputs/tables/table_3_*.csv`, `table_4_per_ligament_mae.csv` |
| Table S9 (selected models) | `P2/run_part2.py` | `P2/outputs/table_P2_6_selected_models.csv` |
| Table S10 (ablation by class, side-constraint re-run) | `paper/revision_analyses.py ablation no_side_constraint` | `REV/table_ablation_components.csv`, `REV/table_ablation_no_side_constraint.csv` |
| Table S11 (compactness by subject) | `paper/revision_analyses.py compactness` | `REV/region_compactness_per_vertebra.csv` |
| Tables S12–S13, Fig. S3 (residual interpretability) | `paper/revision_analyses.py interpretability`, `paper/figures_main.py` `figS3` | `REV/table_residual_agreement.csv`, `REV/feature_importance_*.csv`, `REV/residual_vectors_heldout.csv`, `paper/outputs/figures/figS3_residual_vectors.{pdf,png}` |
| Table S14 (atlas and ICP) | `paper/revision_analyses.py atlas` | `REV/table_atlas_icp.csv` |
| Table S15 (reproducibility) | `paper/reproducibility_check.py` | `REV/reproducibility_table.{csv,tex}` |
| Table S16 (ICP seed sensitivity; Sec. 4.4, Fig. 10, Limitations) | `paper/icp_seed_sensitivity.py run 0 … 9`, then `summary` | `paper/outputs/icp_seed_sensitivity/{offset_*.json,summary.csv,summary.json,tab_icp_seeds.tex}` |

| Table S17 (region verification) | `paper/region_verification.py` | `paper/outputs/region_verification/{region_verification_by_class,region_verification_per_vertebra,bands_fold_S03}.csv`, `tab_region_verification.tex` |
| Figs. S4–S5 (method on real data) | `paper/figures_main.py` `fig1`, `fig4` | `paper/outputs/figures/fig1_pipeline.*`, `fig4_residual_correction.*` |
| Section S16, Fig. S6 (ALL and PLL margins) | `paper/margin_verification.py` | `paper/outputs/margin_verification/{margin_check,margin_zn_by_vertebra}.csv`, `margin_summary.json`, `fig_margins_ALL_PLL.{pdf,png}` |
| Section S17, Fig. S7 (previous Fig. 7, unchanged) | `paper/fig6_qualitative_loso.py` | `paper/outputs/fig6_qualitative_loso_S03_L4.png` |
| Section S18, Fig. S8 (calibrated GCZ search regions) | `paper/figures_anatomy.py` | `paper/outputs/figures/fig_search_regions.{pdf,png}` |
| Section S19, Table S18 (step-by-step ITL correction on S03 L4) | `paper/itl_trace.py` | `paper/outputs/revision/itl_trace_S03_L4.{csv,json}`, `tab_itl_trace.tex` |
| Section S19, independent checks of the ITL result (errors from the raw annotation files, position on the mesh, S03 leakage test, S03 fold without the side constraint) | `paper/itl_double_check.py` | `paper/outputs/revision/itl_double_check.{csv,json}`, `itl_gcz_origin.csv` (why the GCZ points miss the tips) |

Every figure is listed with its input files in `docs/FIGURE_AUDIT.md` and
`paper/outputs/figures/figure_audit.csv` (written by `paper/figures_main.py`); the candidate
regions are checked against the expert annotations in `docs/REGION_VERIFICATION.md`.

## Final submission (numbering of the final manuscript)

| Item | Content | Script | Output |
|---|---|---|---|
| Fig. 17 | Two-panel comparison of GCZ, GCZ-RL, SLD (Expert-Annotated and Experimental Datasets) | `external/c04_comparison_figure.py` | `external/outputs/figures_revised/fig_dataset_comparison.*`, `data/fig_dataset_comparison_values.csv` |
| Figs. 18–21 | Experimental Dataset: candidates, qualitative, quantitative, independence | `external/c04b_experimental_figures.py` | `external/outputs/figures_revised/fig_experimental_*` |
| Tables 20–25 | Experimental Dataset tables | `external/c05_tables.py` (scores: `c02_score_all.py`, SLD: `c07_sld_steps.py`) | `manuscript/tables/tab_ext_*.tex` |
| Section 4.6, Figs. 22–23 | Per-landmark error analysis of GCZ-RL; per-vertebra MAE | `external/c09_error_analysis.py` | `external/outputs/c09_error_analysis/`, `figures_revised/fig_error_analysis.*`, `fig_per_vertebra.*` |
| Section 3.11, reference freeze | Verification of the 69 candidates (identity, vertebra, surface, side, duplicates, uncertainty flags) | `external/c10_reference_verification.py` | `external/outputs/c10_reference_verification/` |
| Supplementary S22, Tables S14–S16, Fig. S3 | Extension experiments of the residual correction (negative result) | `extensions/run_loso2.py`, `evaluate_loso2.py`, `evaluate_experimental2.py`, `tables2.py`, `figures2.py`, `fill_results_text.py` | `extensions/outputs/` (not committed), `manuscript/tables/tab_s_ext_*.tex` |
| All Experimental, error-analysis, and S22 numbers | Claim check (103 claims, figure panels, tables, terminology) | `external/c06_check_text.py` | `external/outputs/c06_check/` |
| Table (subject level), Supplementary S23 | Subject-level statistics, leave-one-subject-out sensitivity | `paper/subject_level_statistics.py` | `paper/outputs/subject_statistics/` |
| Section 4.4 (reproducibility of the registrations), Supplementary S24 | Registration audit, root cause, repeatability | `paper/registration_audit.py` | `paper/outputs/registration_audit/` |
| Section 4.5, Supplementary S25 | Anatomical review of the candidates | `external/c11_anatomical_qc.py` | `external/outputs/c11_anatomical_qc/`, `fig_s_anatomical_review`, `fig_s_cl_itl_closeups` |
| Section 4.6, Supplementary S26 | Point-level errors with QC status; failure cases; coverage | `external/c12_experimental_error_analysis.py`, `c13_sld_coverage.py` | `external/outputs/c12_error_analysis/`, `c13_coverage/` |
| Claims of the revision | Verification | `external/c14_check_resolution.py` | `external/outputs/c14_check/` |
| Section 3.11 (candidate version 2), Supplementary S27 | Audit and versioned dataset of the footprint-guided CL/ITL candidates | `external/c15_candidate_v2.py` | `external/outputs/c15_candidate_v2/` |
| Section 4.5, Table (candidate versions), Supplementary S27, Fig. S7 | Frozen predictions against versions 1 and 2; old-versus-new comparison | `external/c16_score_candidate_v2.py` | `external/outputs/c16_candidate_v2_scores/`, `fig_s_candidate_v2` |
| Claims of the candidate-version-2 passages | Verification | `external/c17_check_candidate_v2.py` | `external/outputs/c17_check/` |
| Section 3.10 (validation paragraph), Section 4.4, Supplementary S28 | Fold audit, point-level class and subject results, SLD recomputation, sensitivity runs | `paper/validation_sensitivity.py` (modes audit, ligaments, stats, sld, et_seeds, atlas, icp_seeds, mesh, zones, summary) | `paper/outputs/validation/` |
| Section 4.4 tables (seven classes, subject by class, sensitivity); Supplementary Tables of S28 | LaTeX rows | `paper/validation_tables.py`, `paper/validation_inventory.py` | `paper/outputs/validation/tables/` |
| Section 4.4 figures (seven classes; sensitivity) | Figures | `paper/validation_figures.py` | `paper/outputs/validation/figures/` |
| Claims of the validation passages | Independent verification | `paper/check_validation.py` | `paper/outputs/validation/claim_check.csv` |

Note (validation round, 27 November 2026): a new Section 4.4 with three tables and two figures was inserted after the primary evaluation, so later sections, tables, and figures of the main text are renumbered; `docs/LABEL_CONCORDANCE.csv` gives the current number of every label.

Additions of the SLD round (28 November 2026):

| Item | Content | Script | Output |
|---|---|---|---|
| Tables 5, 7, 9, 10; Fig. 19A | SLD of the primary evaluation (3D Slicer + SlicerVMTK) | `external/sld_slicer/sld_slicer_run.py`, `paper/sld_slicer_checkpoint.py`, `part2_patient_loso_14/run_part2.py` | `checkpoints/sld_slicer_vmtk.pkl`, `paper/outputs/sld_slicer_vmtk/` |
| (reproducibility record; not in the manuscript) | SLD on the Experimental Dataset, released and per-vertebra isolation | `external/c21_score_sld_full.py` | `external/outputs/c21_sld_full/` |
| Supplementary S29 (Tables of S29) | environment, verification, routine calls, orientation diagnosis | `external/c18`, `c20`–`c24` | `external/outputs/c18_sld_diagnosis/`, `c20`–`c24` |
