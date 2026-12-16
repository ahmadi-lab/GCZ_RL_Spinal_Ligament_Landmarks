# Experimental Dataset: frozen GCZ / GCZ-RL and SLD on a lumbar spine model

Scripts for Sections 3.11, 4.6, and 4.7 of the manuscript and Supplementary Sections S20–S21.

The fold models of the primary evaluation are applied, without retraining, to the five lumbar vertebrae of an ANSYS model. They are compared with 69 **expert-guided candidate attachment landmarks** (package `ANSYS_Crosses_Only_20261124`, the colored X markers). The candidates were placed with guidance from transferred expert footprints, and their classes are provisional. **They are not independent ground truth.** The analysis therefore measures anatomical consistency with the expert annotation convention, and it reports three quantities separately:
- model error;
- expert proximity;
- registration accuracy.

No finite element simulation is run.

## Inputs (not redistributed)

* **ANSYS exports**, placed in `external/ansys_source_exports/` (or set `GCZRL_ANSYS_ROOT`):
  - `ligament_coordinates.csv`, `ligament_details.csv`, `ligament_merged_verified.csv`;
  - `vertebra_export/L1..L5_nodes.csv` and `L1..L5_elements.csv`.

  Sharing them requires the permission of the model's owners.
* **Candidate package** (the colored X markers), placed in `external/ansys_candidates/` (or set `GCZRL_CANDIDATES`):
  - `ANSYS_points_X_only.csv` (SHA-256 `aafb45a90b3b10f8…`);
  - `ANSYS_xyz_only.csv`;
  - `README.txt`.

  Same permission applies.
* **SpineToolkit data** of the primary evaluation: run `python scripts/fetch_data.py` (1678/1678 checksums).
* **Fold models** of the primary evaluation, written by `python part2_patient_loso_14/run_part2.py` (or by `RUN_ALL.ps1` / `run_all.sh`).

## Commands (from the repository root, Python 3.11, `requirements.txt`)

```bash
python part2_patient_loso_14/run_part2.py        # fold models (stored ICP alignments)
cd external
# source model, surfaces, frame, frozen predictions (unchanged by the revision)
python a01_audit_ansys.py      # spring records, Tet10 surface reconstruction, QC
python a02_frame.py            # ANSYS -> LPS frame from anatomy (signed axis permutation; identity)
python a03_reference.py        # position rule (used by b01 for the disputed-class sensitivity subset)
python a04_independence.py     # shape distance of every ANSYS vertebra to the training vertebrae
python a05_verify_folds.py     # the folds reproduce the archived GCZ-RL predictions (98/98 sets)
python a06_predict.py          # GCZ, GCZ + projection, GCZ-RL on the five vertebrae, three folds; logs every opened file
for k in 1 2 3 4; do python a06_predict.py --offset $k; done    # ICP seeds shifted by 10000*k
# revised candidate landmarks (the analysis reported in the manuscript)
python b01_revised_reference.py  # audit of the 69 candidates; freezes and hashes the reference (refuses to run once b02 has scored)
python b02_score.py              # protocol.json before scoring; matched distance, Pass@d, R->P, P->R, per class/vertebra, paired, sensitivity
python b02b_components.py        # POST HOC: deviation components and normalized positions; unchanged cases vs alpha
python b03_leakage.py            # expert proximity (GCZ atlas transfer; independent same-level registration) and registration accuracy
python b04_figures.py            # Figs. 17-20 and Supplementary Fig. S2 (PDF, SVG, PNG) with data CSVs; internal audit figure
python b05_tables.py             # Tables 20-25 and S7, S9-S12 -> manuscript/tables
# SLD on the Experimental Dataset, unified scoring, label audit, figures and tables of the final manuscript
python c00_spinelib_local.py <SpineToolkit copy> <repository root>   # SpineLib verified against scripts/spinelib_files.csv
                                                                     # (or: python scripts/fetch_spinelib.py)
python c01_sld_predict.py --verify Verse561   # SLD reproduces the stored SLD output of the primary evaluation (28/28 sets)
python c01_sld_predict.py --experimental      # SLD on the five vertebrae as released (output: ALL and PLL; see the run record)
python c01b_sld_diagnose.py                   # logging-only diagnosis of where SLD stops on these meshes
python c07_sld_steps.py --verify Verse561 --experimental  # the released SLD routines one at a time (output: ALL, PLL, SSL, ITL; S02 reproduced exactly)
python c02_score_all.py          # GCZ, GCZ + projection, GCZ-RL, SLD (c07) with code/ligament/metrics.py (conventions of Table 5)
python c03_label_audit.py        # side labels, normalized position, distance to the articulating vertebra (CL), dependence
python c03b_joint_gap.py         # facet joint gaps of both datasets
python c04_comparison_figure.py  # Fig. 17: Panel A Expert-Annotated Dataset (Table 5), Panel B Experimental Dataset
python c04b_experimental_figures.py   # Figs. 18-21
python c05_tables.py             # Tables 20-25 and S7, S9-S13 -> manuscript/tables
python c08_cl_proposal.py        # CL positions proposed for review by the authors (never used for scoring)
python c09_error_analysis.py     # Figs. 22-23: per-landmark error analysis of GCZ-RL and per-vertebra MAE, both datasets
python c10_reference_verification.py   # identity, vertebra, surface, side, duplicates, and uncertainty flags of the 69 candidates
python c11_anatomical_qc.py      # anatomical review of the candidates (no prediction used); proposals for clinician review (never scored)
python c12_experimental_error_analysis.py   # point-level errors with QC status; associations; failure cases
python c13_sld_coverage.py       # coverage of the comparison and reasons for unavailable SLD results
python c14_check_resolution.py   # claims of the revision (subject statistics, registration audit, QC, errors, coverage)
python c15_candidate_v2.py       # audit of candidate version 2 (29 CL/ITL positions) and the versioned dataset; version 1 unchanged
python c16_score_candidate_v2.py # frozen predictions scored against versions 1 and 2 (exploratory); old-versus-new point comparison
python c17_check_candidate_v2.py # claims of the candidate-version-2 passages
python ../paper/supplement_table_rows.py   # rows of Supplementary Tables S17-S21 and S32 from the outputs above (--check compares)
python c06_check_text.py         # every number of the Experimental passages, the error analysis, and Supplementary S22;
                                 # figure panels vs tables; terminology (GCZRL_MS_TOOLS: manuscript build scripts)
python -m unittest discover -s tests
```

Pass@d in Tables 20-25 and Fig. 17 follows Table 5: the share of matched pairs within d mm per vertebra-class case,
averaged over the cases of a class and then over the classes. A macro average is reported only for a method with output for
every class; missing outputs are reported, never imputed.

Rebuilding the PDFs: run `latexmk -pdf main.tex`, then `latexmk -pdf supplementary.tex`, in `manuscript/`. The supplement reads the main-text numbers from `main.aux`, so compile the main text first.

`a07_score.py` to `a11_check_text.py` scored the earlier reference: the 68 spring-end locations, with classes from the position rule. That reference is obsolete, and no manuscript number comes from their scores; later scripts reuse their helper functions and tables (for example `b04_figures.py` imports the renderer of `a09_figures.py`), so they are kept.

## Rules that keep the analysis honest

* **Predictions came first.** The predictions (`outputs/a06_predict/predictions.csv`) were computed before the candidates existed and are not recomputed. `a06_predict.py` never opens a reference file.
* **The reference is frozen before scoring.** The candidate table is audited and frozen before any score is computed (SHA-256 in `outputs/b01_revised/audit.json`). `b02_score.py` refuses to run if the table changed, and it records the analysis plan with both checksums before scoring.
* **Nothing is tuned on the specimen.** Nothing is fitted, tuned, or selected on the Experimental Dataset, and all three folds are reported. No confidence intervals are computed (one specimen, five correlated vertebrae).
* **Coordinates are never edited.** Candidate coordinates are never moved or edited.
* **Confirmation workflow.** If the classes are later confirmed or corrected by an independent annotator:
  1. replace `Ligament_provisional` in a new package;
  2. delete `outputs/b02_score`;
  3. rerun `b01` to `b05`, then `c02` to `c17` and `c06_check_text.py`.

  The new checksum is recorded automatically.

## SLD in 3D Slicer with SlicerVMTK (round of 28 November 2026)

`sld_slicer/` runs the released SLD inside 3D Slicer 5.12.4 with SlicerVMTK (setup, job files, run, diagnostics); see
[../docs/SLD_SLICER.md](../docs/SLD_SLICER.md). Outputs are written to `outputs/c19_sld_slicer/`.

```bash
python c18_sld_diagnose.py            # instrumented diagnosis: regions, ISL and CL steps (Experimental, both mesh readings; Verse581)
python c20_sld_standalone_variants.py --experimental --verse Verse005 Verse561 Verse581 # the three variants outside Slicer (VMTK substitute), for comparison
python c21_score_sld_full.py          # every SLD variant in both environments, with GCZ and GCZ-RL, against the frozen candidates
python c22_sld_expert_annotated_check.py  # 3D Slicer vs earlier SLD on the 14 vertebrae of the primary evaluation
python c23_sld_orientation.py         # orientation diagnosis of SLD for all 19 lumbar vertebrae (no annotation read)
python c24_sld_on_surface.py          # distance of every 3D Slicer SLD landmark to the input surface
```

The SLD results of `c02_score_all.py` and of the tables and figures are those of the released implementation in 3D Slicer
(`outputs/c21_sld_full/predictions_sld_slicer_released.csv`); `c01`, `c01b`, and `c07` document the earlier run outside Slicer.

## Surface input and replay of the residual stage (29-30 November 2026)

`a06_predict.py` passes each Experimental surface with one entry per vertex (`external_vertices`), as the primary evaluation; the
earlier run passed the STL triangle list with every vertex repeated for each incident triangle (`external_vertices_triangle_soup`).
`c29_unique_vertices.py` is the protocol-fixed repetition that preceded the change, `c28_gczrl_correction_diagnosis.py` replays the
residual stage with the archived fold models (default: reported run; `--earlier`: the earlier run), and
`c30_experimental_numbers.py` collects the numbers of the corresponding manuscript paragraph and Supplementary Section S30.
