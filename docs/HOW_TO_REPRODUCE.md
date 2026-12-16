# How to reproduce every figure and table of the paper

This guide shows, step by step, how to regenerate all figures and tables of the GCZ-RL paper from this repository, where the code of
each one is, and how to check that the result equals the manuscript. A screen recording of a complete run from a fresh clone
accompanies it (see the end of this page).

## 1. What you need

| Item | Needed for | How to get it |
|---|---|---|
| Windows 10/11 with PowerShell (Linux/macOS: `run_all.sh` for the core analyses) | everything | — |
| Git | the repository | <https://git-scm.com> |
| Python 3.11 with the pinned packages of `requirements.txt` | everything | created automatically (`uv` or `py -3.11`) |
| About 8 GB of free disk space | outputs, the HTML figures of the original notebook | — |
| Internet access (first run) | the expert annotations and meshes (SpineToolkit, 1678 files, checksum-verified) | downloaded by `scripts/fetch_data.py` |
| MiKTeX or TeX Live (`latexmk`) | compiling `manuscript/main.pdf` and `supplementary.pdf` | <https://miktex.org> |
| 3D Slicer 5.12.4 and a SpineToolkit checkout at commit `62f39cf` | SLD in its intended environment (Table S32; SLD columns) | [docs/SLD_SLICER.md](SLD_SLICER.md) |
| Experimental Dataset inputs (ANSYS exports, candidate packages) | Section 4.6, Figures 19–25, Tables 24–30, S8–S13, S20–S23, S33–S35 | not redistributed; permission of the model's owners |

Without 3D Slicer or the Experimental inputs, the run skips those parts and the final report lists their items as `NOT RUN`.
The manuscript is not part of the repository: pass your copy with `-Manuscript <folder>` (it is copied into `manuscript/`, which
git ignores) to compile the PDFs and compare every number, table, and figure with the paper; without it, every output is still
produced and those comparisons are reported as skipped. `experimental_data/recompute_results.py` still reproduces the Experimental
scores (5.28 and 5.70 mm) from the stored predictions.

## 2. Where the code is

| Folder | What it contains | Paper items |
|---|---|---|
| `code/ligament/` | the method and the evaluation: `gcz.py` (calibrated zones, atlas transfer), `gczrl.py` (bounded residual correction, projection), `metrics.py` (Hungarian matching, MAE, Pass@5, matching-independent metrics) | all |
| `part1_dissertation_57/` | development analysis on 57 vertebrae (`run_part1.py`) and the original notebook (`original_notebook/`) | Tables 3, 31, 32, S5; Figure 26; Fig. S1 |
| `part2_patient_loso_14/` | primary evaluation: patient-level leave-one-subject-out on 14 lumbar vertebrae (`run_part2.py`), data-leakage test | Tables 2, 5, 6, 8, 9 and the numbers of the abstract |
| `paper/` | one script per figure or table of the journal paper (`figures_main.py`, `figures_anatomy.py`, `revision_tables.py`, `validation_*.py`, ...) and the checks (`check_*.py`) | Figures 2, 7–18, 26; Tables 7, 10–23, S17–S19, S24–S32 |
| `external/` | Experimental Dataset, scripts `a01`–`c30` in run order (`external/README.md`); `sld_slicer/` runs SLD in 3D Slicer | Figures 19–25; Tables 24–30, S8–S13, S20–S23 |
| `extensions/` | extension experiments of the residual correction | Tables S14–S16; Fig. S3 |
| `scripts/` | `fetch_data.py`, `fetch_spinelib.py`, `compare_outputs.py`, `check_paper_items.py` | — |
| `docs/PAPER_MAP.md` | **every figure and table → the script that makes it → the file in `manuscript/`** | all 97 items |
| `manuscript/` | not in the repository: your local copy of the paper (`-Manuscript`), used for the comparisons | — |

To find the code of one item, look it up in [PAPER_MAP.md](PAPER_MAP.md): for example *Figure 22 → `fig_experimental_quantitative.pdf`
→ `external/c04b_experimental_figures.py`*.

## 3. Run everything with one command

```powershell
git clone https://github.com/ahmadi-lab/GCZ_RL_Spinal_Ligament_Landmarks.git
cd GCZ_RL_Spinal_Ligament_Landmarks
powershell -ExecutionPolicy Bypass -File .\REPRODUCE_PAPER.ps1 `
    -SlicerExe    "C:\path\to\Slicer-5.12.4\Slicer.exe" `
    -SpineToolkit "C:\path\to\SpineToolkit-62f39cffdc3957f2de35b5647c4e7bc9c79f9d28" `
    -AnsysRoot    "C:\path\to\ansys_source_exports" `
    -Candidates   "C:\path\to\ANSYS_Crosses_Only_20261124" `
    -CandidatesV2 "C:\path\to\CL_ITL_Expert_Neighborhood_Review_20261125"
```

All parameters are optional; with none, the script runs everything that needs only the public data. It prints each stage and
step with its time, writes the full output to `logs\reproduce_<date>.log`, and stops at the first failure. After fixing the cause,
run the same command with `-Resume` to continue from the failed step.

| Stage | What it does | Paper items | Time (8-core laptop) |
|---|---|---|---|
| 0 | Python environment, download and checksum the data | — | 1.5 min |
| 1 | Experimental surfaces from the ANSYS model, frame | — | 1 min |
| 2 | SLD in 3D Slicer with SlicerVMTK | SLD columns of Tables 5–9; Table S32 | 1 h (includes a second, repeat Slicer run) |
| 3 | development analysis, original notebook, regressor comparison, primary evaluation, leakage test, ICP seeds, figures and tables of the paper | Figures 2, 7–10, 13–18, 26; Tables 2–9, 14–23, 31, 32 | 2 h 55 min |
| 4 | validation round: subject statistics, registration audit, seeds, atlases, mesh perturbations | Figures 11–12; Tables 10–13, S17–S19, S24–S31 | 3 h 50 min |
| 5 | Experimental Dataset: frozen-model predictions, scoring, expert proximity | Tables 24–29, S8–S12; Fig. S2 | 40 min |
| 6 | extension experiments | Tables S14–S16; Fig. S3 | 40 min |
| 7 | Experimental Dataset: SLD, figures, tables, anatomical review, diagnosis | Figures 19–25; Tables 30, S13, S20–S23, S33–S35 | 35 min |
| 8 | copy every output into `manuscript/`, rebuild the typed tables, compile the PDFs, run every check | all | 2 min |
| | **total** | | 9 h 50 min |

## 4. Check the result

The last two steps of the run compare everything with the manuscript:

* `scripts/compare_outputs.py` lists every committed file that the run rewrote with different content (`CHANGED`), separating
  floating-point noise, rendering noise of images, and run provenance.
* `scripts/check_paper_items.py` writes **`logs/paper_items_report.md`**: for each of the 97 figures and tables, the script that
  made it, whether this run produced it, and whether it is identical to the manuscript.

The checks of the text are part of the run as well: `paper/check_text_numbers.py` (numbers of the text), `paper/check_tables.py`
(every cell of the typed tables), `paper/check_validation.py`, `paper/reproducibility_check.py`, and `external/c06`, `c14`, `c17`
(every number of the Experimental passages).

## 5. Regenerate one figure or table

Each script can be run on its own once its inputs exist (Part 2 for almost everything of the primary evaluation):

```powershell
.venv\Scripts\python.exe part2_patient_loso_14\run_part2.py          # fold models and Tables 5, 6 (minutes)
.venv\Scripts\python.exe paper\figures_main.py                       # Figures 2, 7, 8, 16, 17, 18
.venv\Scripts\python.exe paper\typed_tables.py                       # tables typed in the LaTeX source -> paper\outputs\typed_tables
.venv\Scripts\python.exe paper\build_manuscript_assets.py --pdf      # copy outputs into manuscript\ and compile the PDFs
```

Tables typed directly in the LaTeX source (Tables 1–6, 8, 9, 31, 32, S2, S4, S5, S33–S35) are rebuilt from the outputs by
`paper/typed_tables.py` into `paper/outputs/typed_tables/` (CSV and LaTeX rows) and compared row by row with the manuscript.

## 6. What no script produces

Six figures are illustrations drawn for the original manuscript and plot no data: Figures 1, 3, 4, 5, 6 (workflow, preprocessing,
calibration, prediction, and correction schematics) and Figure 27 (illustration of the matching diagnostic). They are stored as
images in `manuscript/figs/` and listed as `DRAWN` in the report.

## 7. Good to know

* **Registration.** The reported numbers use the stored ICP alignments of the primary evaluation. Recomputing the alignments can
  select a different atlas for a few vertebrae on another computer; Table 20 and Section 3.10 report this sensitivity.
* **Warnings.** scikit-learn may print a warning about `sklearn.utils.parallel.delayed` many times; it does not affect the
  results, and the log keeps only its count.
* **Disk.** The original notebook writes about 1.5 GB of interactive HTML figures.
* **Path length.** On Windows, clone into a short folder (the 260-character path limit).

## Recorded run

A screen recording of a complete run of `REPRODUCE_PAPER.ps1` from a fresh clone accompanies the release. All times above were
measured in that run, on an 8-core laptop.
