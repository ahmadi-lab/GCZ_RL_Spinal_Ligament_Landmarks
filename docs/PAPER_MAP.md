# Paper item, script, and file

Every figure and table of the final manuscript (1 December 2026): 97 items, 34 figures (6 drawn schematics without data, hence without a generating script) and 63 tables. Paths are relative to the repository root. *Files* are the files in `manuscript/figs`, `manuscript/supplementary_figs`, or `manuscript/tables`; `paper/build_manuscript_assets.py` copies them from the script outputs. A table *written in the manuscript source* is typed in `manuscript/main.tex` or `manuscript/supplementary.tex`; its values are compared with the code outputs by the script under *Checked by*.

## Main text

| Item | Label | Files | Generating script | Checked by | Note |
|---|---|---|---|---|---|
| Table 1 | `tab:dataset` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Figure 1 | `fig:gcz_landmark_pipeline` | fig_gcz_pipeline_benchmark_style4.png |  |  | illustration (drawn schematic; no data are plotted) |
| Figure 2 | `fig:pipeline_real` | fig1_pipeline.pdf | paper/figures_main.py |  |  |
| Figure 3 | `fig:preprocess_montage` | fig_preprocessing_montage.png |  |  | illustration (drawn schematic; no data are plotted) |
| Figure 4 | `fig:threshold_candidate` | fig_threshold_candidate_combined1.png |  |  | illustration (drawn schematic; no data are plotted) |
| Figure 5 | `fig:prediction_pipeline` | fig_prediction_pipeline.png |  |  | illustration (drawn schematic; no data are plotted) |
| Figure 6 | `fig:gcz_residual_learning_framework` | gcz_residual_learning_framework.png |  |  | illustration (drawn schematic; no data are plotted) |
| Figure 7 | `fig:correction_real` | fig4_residual_correction.pdf | paper/figures_main.py |  |  |
| Table 2 | `tab:selected` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table 3 | `tab:alignment` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table 4 | `tab:residual_model_selection` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table 5 | `tab:loso_ligament` |  |  | external/c06_check_text.py; paper/check_tables.py | table written in the manuscript source; values checked |
| Table 6 | `tab:loso_subject` |  | paper/validation_sensitivity.py | paper/check_tables.py | table written in the manuscript source; values checked |
| Figure 8 | `fig:patient_level` | fig5_patient_level.pdf | paper/figures_main.py |  |  |
| Figure 9 | `fig:qualitative_loso` | fig_qualitative_insets.pdf | paper/figures_anatomy.py |  |  |
| Figure 10 | `fig:qualitative_complete` | fig_qualitative_loso_S03_L4_slicer.png | paper/fig6_qualitative_loso.py |  |  |
| Table 7 | `tab:overall` | tab_overall.tex | paper/revision_tables.py |  |  |
| Table 8 | `tab:accounting` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table 9 | `tab:indep` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table 10 | `tab:subject_stats` | tab_subject_stats.tex | paper/subject_level_statistics.py | external/c14_check_resolution.py |  |
| Table 11 | `tab:val_class_points` | tab_val_class_points.tex | paper/validation_tables.py | paper/check_validation.py |  |
| Table 12 | `tab:val_subject_class` | tab_val_subject_class.tex | paper/validation_tables.py | paper/check_validation.py |  |
| Figure 11 | `fig:val_classes` | fig_validation_classes.pdf | paper/validation_figures.py |  |  |
| Table 13 | `tab:val_sensitivity` | tab_val_sensitivity.tex | paper/validation_tables.py | paper/check_validation.py |  |
| Figure 12 | `fig:val_sensitivity` | fig_validation_sensitivity.pdf | paper/validation_figures.py |  |  |
| Table 14 | `tab:compactness` | tab_compactness.tex | paper/revision_tables.py |  |  |
| Table 15 | `tab:compact_subject` | tab_compactness_by_subject.tex | paper/revision_tables.py |  |  |
| Table 16 | `tab:region_verification` | tab_region_verification.tex | paper/region_verification.py |  |  |
| Table 17 | `tab:ablation` | tab_ablation.tex | paper/revision_tables.py |  |  |
| Table 18 | `tab:ablation_class` | tab_ablation_class.tex | paper/revision_tables.py |  |  |
| Table 19 | `tab:atlas` | tab_atlas.tex | paper/revision_tables.py |  |  |
| Table 20 | `tab:icp_seeds` | tab_icp_seeds.tex | paper/icp_seed_sensitivity.py |  |  |
| Table 21 | `tab:resid_agree` | tab_residual_agreement.tex | paper/revision_tables.py |  |  |
| Table 22 | `tab:importance` | tab_importance.tex | paper/revision_tables.py |  |  |
| Table 23 | `tab:itl_trace` | tab_itl_trace.tex | paper/itl_trace.py |  |  |
| Figure 13 | `fig:regions_footprints` | fig_regions_margins.pdf | paper/figures_anatomy.py |  |  |
| Figure 14 | `fig:search_regions` | fig_search_regions.pdf | paper/figures_anatomy.py |  |  |
| Figure 15 | `fig:margins` | fig_margins_ALL_PLL.pdf | paper/margin_verification.py |  |  |
| Figure 16 | `fig:components` | fig7_components.pdf | paper/figures_main.py |  |  |
| Figure 17 | `fig:icp_seeds` | fig8_icp_seeds.pdf | paper/figures_main.py |  |  |
| Figure 18 | `fig:residual_vectors` | figS3_residual_vectors.png | paper/figures_main.py |  |  |
| Figure 19 | `fig:dataset_comparison` | fig_dataset_comparison.pdf | external/c04_comparison_figure.py | external/c06_check_text.py; external/c17_check_candidate_v2.py |  |
| Table 24 | `tab:ext_dataset` | tab_ext_dataset.tex | external/a10_tables.py; external/b05_tables.py |  |  |
| Figure 20 | `fig:ansys_candidates` | fig_experimental_candidates.pdf | external/c04b_experimental_figures.py |  |  |
| Table 25 | `tab:ext_overall` | tab_ext_overall.tex | external/a10_tables.py; external/b05_tables.py; external/c05_tables.py | external/c06_check_text.py |  |
| Figure 21 | `fig:ansys_qualitative` | fig_experimental_qualitative.pdf | external/c04b_experimental_figures.py |  |  |
| Table 26 | `tab:ext_class` | tab_ext_class.tex | external/a10_tables.py; external/b05_tables.py; external/c05_tables.py | external/c06_check_text.py |  |
| Table 27 | `tab:ext_level` | tab_ext_level.tex | external/a10_tables.py; external/b05_tables.py; external/c05_tables.py | external/c06_check_text.py |  |
| Figure 22 | `fig:ansys_quantitative` | fig_experimental_quantitative.pdf | external/c04b_experimental_figures.py |  |  |
| Table 28 | `tab:ext_sensitivity` | tab_ext_sensitivity.tex | external/a10_tables.py; external/b05_tables.py; external/c05_tables.py |  |  |
| Table 29 | `tab:ext_independence` | tab_ext_independence.tex | external/b05_tables.py |  |  |
| Figure 23 | `fig:ansys_independence` | fig_experimental_independence.pdf | external/c04b_experimental_figures.py; external/c11_anatomical_qc.py |  |  |
| Table 30 | `tab:ext_candidate_v2` | tab_ext_candidate_v2.tex | external/c16_score_candidate_v2.py | external/c06_check_text.py; external/c17_check_candidate_v2.py |  |
| Figure 24 | `fig:error_analysis` | fig_error_analysis.pdf | external/c09_error_analysis.py |  |  |
| Figure 25 | `fig:per_vertebra` | fig_per_vertebra.pdf | external/c09_error_analysis.py |  |  |
| Table 31 | `tab:literature` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Figure 26 | `fig:literature_chart` | fig11_development_results.pdf | paper/fig11_development.py |  |  |
| Table 32 | `tab:matching_versions` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Figure 27 | `fig:overlay` | figure4_cropped_labeled1.png |  |  | illustration (drawn schematic; no data are plotted) |

## Supplement

| Item | Label | Files | Generating script | Checked by | Note |
|---|---|---|---|---|---|
| Table S2 | `tab:zones` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table S4 | `tab:regcorr` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Table S5 | `tab:per_ligament` |  |  | paper/check_tables.py | table written in the manuscript source; values checked |
| Figure S1 | `fig:matching_versions` | fig_matching_versions_clean.png | part1_dissertation_57/original_notebook/run_original_notebook.py |  |  |
| Table S8 | `tab:s_independence` | tab_s_independence.tex | external/a10b_supp_tables.py |  |  |
| Figure S2 | `fig:s_review` | fig_s_candidates_review.png | external/b04_figures.py |  |  |
| Table S9 | `tab:s_folds` | tab_s_folds.tex | external/a10b_supp_tables.py; external/b05_tables.py; external/c05_tables.py | external/c06_check_text.py |  |
| Table S10 | `tab:s_seeds` | tab_s_seeds.tex | external/a10b_supp_tables.py; external/b05_tables.py; external/c05_tables.py |  |  |
| Table S11 | `tab:s_registration` | tab_s_registration.tex | external/b05_tables.py |  |  |
| Table S12 | `tab:s_components` | tab_s_components.tex | external/b05_tables.py |  |  |
| Table S13 | `tab:s_label_audit` | tab_s_label_audit.tex | external/c05_tables.py | external/c06_check_text.py |  |
| Table S14 | `tab:s_ext_ablation` | tab_s_ext_ablation.tex | extensions/tables2.py |  |  |
| Figure S3 | `fig:s_extensions` | fig_s_extensions.pdf | extensions/figures2.py |  |  |
| Table S15 | `tab:s_ext_selection` | tab_s_ext_selection.tex | extensions/tables2.py |  |  |
| Table S16 | `tab:s_ext_class` | tab_s_ext_class.tex | extensions/tables2.py | external/c06_check_text.py |  |
| Table S17 | `tab:s_subject_uncertainty` | tab_s_subject_uncertainty.tex | paper/supplement_table_rows.py (from the outputs of paper/subject_level_statistics.py) |  |  |
| Table S18 | `tab:s_loso_sensitivity` | tab_s_loso_sensitivity.tex | paper/supplement_table_rows.py (from the outputs of paper/subject_level_statistics.py) |  |  |
| Table S19 | `tab:s_registration_diff` | tab_s_registration_diff.tex | paper/supplement_table_rows.py (from the outputs of paper/registration_audit.py) |  |  |
| Table S20 | `tab:s_qc_counts` | tab_s_qc_counts.tex | paper/supplement_table_rows.py (from the outputs of external/c11_anatomical_qc.py) |  |  |
| Figure S4 | `fig:s_anatomical_review` | fig_s_anatomical_review.png | external/c11_anatomical_qc.py |  |  |
| Figure S5 | `fig:s_cl_itl` | fig_s_cl_itl_closeups.png | external/c11_anatomical_qc.py |  |  |
| Table S21 | `tab:s_error_qc` | tab_s_error_qc.tex | paper/supplement_table_rows.py (from the outputs of external/c12_experimental_error_analysis.py) |  |  |
| Figure S6 | `fig:s_failure` | fig_s_failure_cases.png | external/c12_experimental_error_analysis.py |  |  |
| Table S22 | `tab:s_coverage` | tab_s_coverage.tex | external/c13_sld_coverage.py | external/c06_check_text.py |  |
| Table S23 | `tab:s_candidate_v2_points` | tab_s_candidate_v2_points.tex | external/c16_score_candidate_v2.py | external/c06_check_text.py; external/c17_check_candidate_v2.py |  |
| Figure S7 | `fig:s_candidate_v2` | fig_s_candidate_v2.png | external/c16_score_candidate_v2.py |  |  |
| Table S24 | `tab:s_val_inventory` | tab_s_val_inventory.tex | paper/validation_inventory.py |  |  |
| Table S25 | `tab:s_val_class_stats` | tab_s_val_class_stats.tex | paper/validation_tables.py |  |  |
| Table S26 | `tab:s_val_failures` | tab_s_val_failures.tex | paper/validation_tables.py |  |  |
| Table S27 | `tab:s_val_et_seeds` | tab_s_val_et_seeds.tex | paper/validation_tables.py |  |  |
| Table S28 | `tab:s_val_icp_fixed` | tab_s_val_icp_fixed.tex | paper/validation_tables.py |  |  |
| Table S29 | `tab:s_val_atlas` | tab_s_val_atlas.tex | paper/validation_tables.py |  |  |
| Table S30 | `tab:s_val_mesh` | tab_s_val_mesh.tex | paper/validation_tables.py |  |  |
| Table S31 | `tab:s_val_pose` | tab_s_val_pose.tex | paper/validation_tables.py |  |  |
| Table S32 | `tab:s_sld_env` | tab_s_sld_env.tex | paper/supplement_table_rows.py (from the outputs of external/c22_sld_expert_annotated_check.py) |  |  |
| Table S33 | `tab:s_gczrl_replay` |  |  |  | table written in the manuscript source; values from external/c28-c30 (Supplementary S30) |
| Table S34 | `tab:s_input_format` |  |  |  | table written in the manuscript source; values from external/c28-c30 (Supplementary S30) |
| Table S35 | `tab:s_qc_metric` |  |  |  | table written in the manuscript source; values from external/c28-c30 (Supplementary S30) |
