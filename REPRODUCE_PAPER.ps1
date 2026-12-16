<#
  GCZ-RL - regenerate every figure and table of the paper from the code (Windows PowerShell).

  Everything RUN_ALL.ps1 does (Part 1, Part 2, the paper analyses) plus the slow analyses, the validation round, SLD in 3D Slicer,
  the Experimental Dataset, and the extension experiments; then it copies every output into manuscript/, compiles the PDFs, runs
  every check, and reports for each of the 97 figures and tables whether this run produced it and whether it equals the paper.

  powershell -ExecutionPolicy Bypass -File .\REPRODUCE_PAPER.ps1 `
      -SlicerExe   "C:\...\Slicer-5.12.4\Slicer.exe" `                 # optional: SLD in 3D Slicer (Table S32; SLD of Tables 5-9)
      -SpineToolkit "C:\...\SpineToolkit-62f39cff..." `                # SpineToolkit checkout (SpineLib), pinned commit 62f39cf
      -AnsysRoot   "C:\...\ansys_source_exports" `                     # Experimental Dataset inputs (not redistributed)
      -Candidates  "C:\...\ANSYS_Crosses_Only_20261124" `
      -CandidatesV2 "C:\...\CL_ITL_Expert_Neighborhood_Review_20261125" `
      -Manuscript  "C:\...\manuscript"                               # optional: your copy of the manuscript (main.tex, ...)

  The manuscript is not part of the repository. With -Manuscript (copied into manuscript\, which git ignores) or an existing
  manuscript\main.tex, the run compiles the PDFs and compares every number, table, and figure with the paper; without it, every
  output is still produced and those comparisons are reported as skipped.

  Without the Experimental inputs or 3D Slicer, those parts are skipped and the report lists their items as NOT RUN.
  -Resume skips the steps that a previous run of this script completed (logs\reproduce_done.txt); use it after fixing a failure.
  Raw data: GCZRL_RAW_ROOT, or fetched into dataset\raw. Python: .venv (created with uv or py -3.11), or the interpreter in PY.
  Run time on an 8-core laptop: about 10 hours (measured: 9 h 50 min).
#>
param([string]$SlicerExe = '', [string]$SpineToolkit = '', [string]$AnsysRoot = '', [string]$Candidates = '', [string]$CandidatesV2 = '',
      [string]$Staging = '', [string]$Manuscript = '', [switch]$Resume)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Py = if ($env:PY) { $env:PY } else { Join-Path $Root '.venv\Scripts\python.exe' }
$env:PYTHONIOENCODING = 'utf-8'; $env:MPLBACKEND = 'Agg'; $env:PYTHONHASHSEED = '0'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Log = Join-Path $Root "logs\reproduce_$Stamp.log"
$Done = Join-Path $Root 'logs\reproduce_done.txt'
$Times = Join-Path $Root 'logs\reproduce_steps.csv'
if (-not $Resume) {
    Set-Content -Path $Done -Value '' -Encoding UTF8
    "{0} {1}" -f ([DateTimeOffset]::Now.ToUnixTimeSeconds()), (Get-Date -Format s) | Set-Content (Join-Path $Root 'logs\reproduce_start.txt') -Encoding ASCII
    'stage,step,seconds,status' | Set-Content $Times -Encoding UTF8
}
$MsDir = Join-Path $Root 'manuscript'
if ($Manuscript) {
    if (-not (Test-Path (Join-Path $Manuscript 'main.tex'))) { Write-Host "No main.tex in $Manuscript" -ForegroundColor Red; exit 1 }
    if ((Resolve-Path $Manuscript).Path -ne (Join-Path $Root 'manuscript')) { Copy-Item -Recurse -Force (Join-Path $Manuscript '*') $MsDir }
}
foreach ($d in 'tables', 'figs', 'supplementary_figs') { New-Item -ItemType Directory -Force (Join-Path $MsDir $d) | Out-Null }   # table rows are written here
$HaveMs = Test-Path (Join-Path $MsDir 'main.tex')
$DoneSet = @{}; if (Test-Path $Done) { Get-Content $Done | Where-Object { $_ } | ForEach-Object { $DoneSet[$_] = 1 } }
$Repeated = 'sklearn\.utils\.parallel\.delayed. should be used with'
$script:Stage = ''; $script:N = 0

function LogLine([string]$t) { [IO.File]::AppendAllText($Log, $t + [Environment]::NewLine) }
function Say([string]$t, [string]$c = 'Gray') { $l = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $t; Write-Host $l -ForegroundColor $c; LogLine $l }
function Stage([string]$name) {
    $script:Stage = $name
    Write-Host ''; Say ('=' * 78) 'Cyan'; Say "STAGE  $name" 'Cyan'; Say ('=' * 78) 'Cyan'
}

# Step "name" "working folder" @(arguments) [-Exe program]: runs one command, logs its output, stops on failure.
function Step([string]$Name, [string]$Dir, [string[]]$A, [string]$Exe = $Py) {
    $script:N++
    $key = "$($script:Stage) | $Name"
    if ($DoneSet.ContainsKey($key)) { Say "skip (done earlier)  $Name" 'DarkGray'; return }
    Say ("STEP {0,3}  {1}" -f $script:N, $Name) 'Yellow'
    Say ("          {0}> {1} {2}" -f $Dir, (Split-Path -Leaf $Exe), ($A -join ' ')) 'DarkGray'
    $t0 = Get-Date
    Push-Location (Join-Path $Root $Dir)
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $Exe @A 2>&1 | ForEach-Object {
        $s = "$_"
        if ($s -notmatch $Repeated -and $s -notmatch '^\s+warnings\.warn\($') { LogLine $s }
        $s
    } | Where-Object { $_ -match '^\[|PASS|FAIL|DIFFER|MISMATCH|verified|reproduced|identical|written|Error|Traceback|ALL_OK|all_ok|OK$|rows|items' } |
        ForEach-Object { Write-Host "          $_" }
    $code = $LASTEXITCODE; $ErrorActionPreference = $prev
    Pop-Location
    $sec = [int]((Get-Date) - $t0).TotalSeconds
    "{0},""{1}"",{2},{3}" -f $script:Stage, $Name, $sec, $(if ($code -eq 0) { 'ok' } else { "exit $code" }) | Add-Content $Times -Encoding UTF8
    if ($code -ne 0) { Say "FAILED  $Name (exit $code) after $sec s - see $Log; fix it and run again with -Resume" 'Red'; exit $code }
    Add-Content $Done $key -Encoding UTF8
    Say ("OK       {0}  ({1} min {2} s)" -f $Name, [int][Math]::Floor($sec / 60), ($sec % 60)) 'Green'
}

Stage '0  Environment and data'
if (-not (Test-Path $Py)) {
    Say 'Creating the Python 3.11 environment (.venv) from requirements.txt ...'
    if (Get-Command uv -ErrorAction SilentlyContinue) { & uv venv --python 3.11 .venv; & uv pip install --python $Py -r requirements.txt }
    else { & py -3.11 -m venv .venv; & $Py -m pip install -r requirements.txt }
}
Step 'Python and packages' '.' @('-c', "import sys, numpy, scipy, sklearn, pandas, trimesh; print('[env] Python', sys.version.split()[0], '| numpy', numpy.__version__, '| scikit-learn', sklearn.__version__)")
$RawRoot = if ($env:GCZRL_RAW_ROOT) { $env:GCZRL_RAW_ROOT } else { Join-Path $Root 'dataset\raw' }
$env:GCZRL_RAW_ROOT = $RawRoot
if (-not (Test-Path (Join-Path $RawRoot 'VerSe_Ligaments_GT'))) {
    Step 'Download the raw data from SpineToolkit and verify every file (SHA-256)' '.' @('scripts\fetch_data.py', '--out', $RawRoot)
}
$HaveExp = $AnsysRoot -and $Candidates -and (Test-Path $AnsysRoot) -and (Test-Path $Candidates)
if ($HaveExp) {
    $env:GCZRL_ANSYS_ROOT = $AnsysRoot; $env:GCZRL_CANDIDATES = $Candidates
    if ($CandidatesV2) { $env:GCZRL_CANDIDATES_V2 = $CandidatesV2 }
    if ($Staging) { $env:GCZRL_STAGING = $Staging }
}
if ($SpineToolkit -and -not (Test-Path (Join-Path $Root 'code\third_party\SpineLib'))) {
    Step 'SpineLib from the local SpineToolkit copy (hash-checked)' 'external' @('c00_spinelib_local.py', $SpineToolkit, $Root)
}

if ($HaveExp) {
    Stage '1  Experimental Dataset: surfaces and frame'
    Step 'a01 ANSYS audit and surface reconstruction' 'external' @('a01_audit_ansys.py')
    Step 'a02 ANSYS frame -> LPS' 'external' @('a02_frame.py')
}

if ($SlicerExe -and (Test-Path $SlicerExe)) {
    Stage '2  SLD in 3D Slicer 5.12.4 with SlicerVMTK'
    if ($SpineToolkit) { $env:GCZRL_SPINETOOLKIT = $SpineToolkit }
    Step 'Slicer setup (SpineLib requirements, SlicerVMTK)' '.' @('--no-main-window', '--no-splash', '--python-script', 'external\sld_slicer\slicer_setup.py') $SlicerExe
    Step 'SLD job files' '.' @('external\sld_slicer\make_jobs.py')
    $env:GCZRL_SLD_OUT = 'external\outputs\c19_sld_slicer'
    $env:GCZRL_SLD_JOBS = 'external\sld_slicer\jobs_expert_annotated.json'
    Step 'SLD in 3D Slicer: Expert-Annotated Dataset (3 subjects)' '.' @('--no-main-window', '--no-splash', '--python-script', 'external\sld_slicer\sld_slicer_run.py') $SlicerExe
    if ($HaveExp) {
        $env:GCZRL_SLD_JOBS = 'external\sld_slicer\jobs_experimental.json'
        Step 'SLD in 3D Slicer: Experimental Dataset' '.' @('--no-main-window', '--no-splash', '--python-script', 'external\sld_slicer\sld_slicer_run.py') $SlicerExe
    }
    Step 'SLD checkpoint of the primary evaluation' '.' @('paper\sld_slicer_checkpoint.py', 'external\outputs\c19_sld_slicer')
    # second, independent Slicer run of the Expert-Annotated Dataset: paper/check_validation.py compares it byte for byte
    $env:GCZRL_SLD_OUT = 'external\outputs\c19_sld_slicer_repeat'
    $env:GCZRL_SLD_JOBS = 'external\sld_slicer\jobs_expert_annotated.json'
    Step 'SLD in 3D Slicer again (repeat run, Expert-Annotated Dataset)' '.' @('--no-main-window', '--no-splash', '--python-script', 'external\sld_slicer\sld_slicer_run.py') $SlicerExe
    $env:GCZRL_SLD_OUT = 'external\outputs\c19_sld_slicer'
}

Stage '3  Development analysis, primary evaluation, and the paper analyses'
Step 'Part 1: development analysis (57 vertebrae)' '.' @('part1_dissertation_57\run_part1.py')
Step 'Original notebook (Supplementary Fig. S1, Tables 32, S5)' '.' @('part1_dissertation_57\original_notebook\run_original_notebook.py')
Step 'Original notebook tables' '.' @('part1_dissertation_57\original_notebook\extract_tables.py')
Step 'Table 4: regressor comparison (about 30 min)' '.' @('paper\table3_regressor_comparison.py')
Step 'Part 2: primary leave-one-subject-out evaluation' '.' @('part2_patient_loso_14\run_part2.py')
Step 'Part 2: data-leakage test' '.' @('part2_patient_loso_14\run_leakage_test.py')
Step 'ICP seed sensitivity, ten complete recomputations (2-3 h)' '.' @('paper\icp_seed_sensitivity.py', 'run', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9')
Step 'ICP seed sensitivity: Table 20' '.' @('paper\icp_seed_sensitivity.py', 'summary')
Step 'Verification of Parts 1 and 2' '.' @('code\verify_all.py')
Step 'Paper numbers' '.' @('paper\make_paper_numbers.py')
Step 'Figure 10: three methods on S03 L4' '.' @('paper\fig6_qualitative_loso.py')
Step 'Figure 10: drawn points = saved predictions' '.' @('paper\check_fig6.py')
Step 'Graphical abstract' '.' @('paper\graphical_abstract.py')
Step 'Component analyses' '.' @('paper\revision_analyses.py')
Step 'Figures 2, 7, 8, 16, 17, 18' '.' @('paper\figures_main.py')
Step 'Table 16: region verification' '.' @('paper\region_verification.py')
Step 'Figure 15: ALL/PLL margins' '.' @('paper\margin_verification.py')
Step 'Figures 9, 13, 14: anatomy' '.' @('paper\figures_anatomy.py')
Step 'Figure 26: development analysis' '.' @('paper\fig11_development.py')
Step 'Table 23: ITL step-by-step trace' '.' @('paper\itl_trace.py')
Step 'ITL independent checks' '.' @('paper\itl_double_check.py')
Step 'Tables 7, 14, 15, 17-19, 21, 22' '.' @('paper\revision_tables.py')

Stage '4  Validation round (Tables 10-13, Figures 11-12, Supplementary Tables S17-S19, S24-S31)'
Step 'Subject-level statistics' '.' @('paper\subject_level_statistics.py')
Step 'Registration audit: log, ties, perturbation, environment' '.' @('paper\registration_audit.py', 'log', 'ties', 'perturb', 'env')
Step 'Registration audit: two complete recomputations' '.' @('paper\registration_audit.py', 'repeat')
Step 'Validation: fold isolation (34 checks)' '.' @('paper\validation_sensitivity.py', 'audit')
Step 'Validation: point-level errors per class' '.' @('paper\validation_sensitivity.py', 'ligaments')
Step 'Validation: subject-level statistics per class' '.' @('paper\validation_sensitivity.py', 'stats')
if (Test-Path (Join-Path $Root 'code\third_party\SpineLib')) { Step 'Validation: earlier SLD run recomputed' '.' @('paper\validation_sensitivity.py', 'sld') }
Step 'Validation: Extra Trees random states (10 runs, ~1 h)' '.' @('paper\validation_sensitivity.py', 'et_seeds', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9')
Step 'Validation: every admissible atlas' '.' @('paper\validation_sensitivity.py', 'atlas')
Step 'Validation: full-ICP seeds with the archived atlas' '.' @('paper\validation_sensitivity.py', 'icp_seeds', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9')
Step 'Validation: mesh perturbations (~40 min)' '.' @('paper\validation_sensitivity.py', 'mesh')
Step 'Validation: zone sizes' '.' @('paper\validation_sensitivity.py', 'zones')
Step 'Validation: registration pose on perturbed meshes' '.' @('paper\validation_sensitivity.py', 'mesh_pose')
Step 'Validation: summary' '.' @('paper\validation_sensitivity.py', 'summary')
Step 'Supplementary Table S24: validation inventory' '.' @('paper\validation_inventory.py')
Step 'Validation tables' '.' @('paper\validation_tables.py')
Step 'Figures 11 and 12' '.' @('paper\validation_figures.py')

if ($HaveExp) {
    Stage '5  Experimental Dataset: frozen-model predictions and scoring'
    Step 'a03 position rule' 'external' @('a03_reference.py')
    Step 'a04 shape distance to the training vertebrae' 'external' @('a04_independence.py')
    Step 'a05 folds reproduce the archived predictions' 'external' @('a05_verify_folds.py')
    Step 'a06 GCZ, GCZ + projection, GCZ-RL (reported run)' 'external' @('a06_predict.py')
    foreach ($k in 1, 2, 3, 4) { Step "a06 ICP seed offset $k" 'external' @('a06_predict.py', '--offset', "$k") }
    Step 'a06 earlier run (repeated vertices)' 'external' @('a06_predict.py', '--triangle-soup')
    Step 'a07 scores of the earlier reference (comparison panel of b04)' 'external' @('a07_score.py')
    Step 'a10b Supplementary Table S8 (b05 and c05 rewrite S9-S10 later)' 'external' @('a10b_supp_tables.py')
    Step 'b01 candidate audit and frozen reference' 'external' @('b01_revised_reference.py')
    Step 'b02 scoring' 'external' @('b02_score.py')
    Step 'b02b deviation components' 'external' @('b02b_components.py')
    Step 'b03 expert proximity and registration accuracy' 'external' @('b03_leakage.py')
    Step 'b04 figures (Supplementary Fig. S2)' 'external' @('b04_figures.py')
    Step 'b05 tables' 'external' @('b05_tables.py')

    Stage '6  Extension experiments (Supplementary Tables S14-S16, Fig. S3)'
    Step 'The GCZ-RL family reproduces the published selection' 'extensions' @('test_repro.py')
    foreach ($k in 0, 1, 2, 3, 4) { Step "Nested selection, seed offset $k (~10 min)" 'extensions' @('run_loso2.py', '--seed-offset', "$k", '--tag', "seed$k") }
    Step 'Outer evaluation of the five seeds' 'extensions' @('evaluate_loso2.py', 'seed0', 'seed1', 'seed2', 'seed3', 'seed4')

    Stage '7  Experimental Dataset: SLD, comparison, figures, tables, diagnosis'
    if (Test-Path (Join-Path $Root 'code\third_party\SpineLib')) {
        Step 'c01 SLD reproduces its stored output (Verse561)' 'external' @('c01_sld_predict.py', '--verify', 'Verse561')
        Step 'c01 SLD as released on the five vertebrae' 'external' @('c01_sld_predict.py', '--experimental')
        Step 'c01b where SLD stops' 'external' @('c01b_sld_diagnose.py')
        Step 'c07 SLD routines one at a time' 'external' @('c07_sld_steps.py', '--verify', 'Verse561', '--experimental')
        Step 'c18 SLD instrumented diagnosis' 'external' @('c18_sld_diagnose.py')
        Step 'c20 SLD variants outside Slicer' 'external' @('c20_sld_standalone_variants.py', '--experimental', '--verse', 'Verse005', 'Verse561', 'Verse581')
    }
    Step 'c03 label audit' 'external' @('c03_label_audit.py')
    Step 'c03b facet joint gaps' 'external' @('c03b_joint_gap.py')
    Step 'c08 CL positions for review (never scored)' 'external' @('c08_cl_proposal.py')
    Step 'c10 reference verification' 'external' @('c10_reference_verification.py')
    # c21 scores SLD; c02 needs it, c04b needs c02, c11 needs c04b, c15 needs c11; c21 runs again after c15
    if (Test-Path (Join-Path $Root 'external\outputs\c19_sld_slicer')) {
        Step 'c21 every SLD variant scored' 'external' @('c21_score_sld_full.py')
        Step 'c22 3D Slicer SLD vs earlier SLD (Supplementary Table S32)' 'external' @('c22_sld_expert_annotated_check.py')
        Step 'c23 SLD orientation' 'external' @('c23_sld_orientation.py')
        Step 'c24 SLD landmarks on the surface' 'external' @('c24_sld_on_surface.py')
    }
    Step 'c02 unified scoring' 'external' @('c02_score_all.py')
    Step 'c04 Figure 19 (both datasets)' 'external' @('c04_comparison_figure.py')
    Step 'c04b Figures 20-23' 'external' @('c04b_experimental_figures.py')
    Step 'c05 Tables 24-29, S8-S13' 'external' @('c05_tables.py')
    Step 'c09 Figures 24-25: error analysis' 'external' @('c09_error_analysis.py')
    Step 'c11 anatomical QC (Supplementary Figs. S4-S5)' 'external' @('c11_anatomical_qc.py')
    if ($CandidatesV2) {
        Step 'c15 candidate version 2 audit' 'external' @('c15_candidate_v2.py')
        Step 'c21 again, with the candidate version 2 table' 'external' @('c21_score_sld_full.py')
    }
    # Extension experiments on the Experimental Dataset (Supplementary Tables S14-S16, Fig. S3)
    foreach ($k in 0, 1, 2, 3, 4) { Step "Experimental Dataset, seed $k" 'extensions' @('evaluate_experimental2.py', "seed$k") }
    foreach ($d in @(@('predictions_expert_annotated.csv', 'GCZ-RL', 'A', 'expert_annotated_gczrl'), @('predictions_expert_annotated.csv', 'GCZ-RL2', 'A', 'expert_annotated_gczrl2'),
                     @('experimental_predictions.csv', 'GCZ-RL', 'B', 'experimental_gczrl'), @('experimental_predictions.csv', 'GCZ-RL2', 'B', 'experimental_gczrl2'))) {
        Step "Per-landmark diagnosis $($d[3])" 'extensions' @('diagnose.py', "outputs/seed0/$($d[0])", $d[1], $d[2], "outputs/diagnosis/$($d[3])_seed0_per_landmark.csv")
    }
    Step 'Feature stability' 'extensions' @('feature_stability.py')
    Step 'Diagnosis figure' 'extensions' @('diag_figure.py', 'outputs/diagnosis/expert_annotated_gczrl_seed0_per_landmark.csv', 'outputs/diagnosis/expert_annotated_gczrl2_seed0_per_landmark.csv', 'outputs/diagnosis/experimental_gczrl_seed0_per_landmark.csv', 'outputs/diagnosis/experimental_gczrl2_seed0_per_landmark.csv')
    Step 'Supplementary Tables S14-S16' 'extensions' @('tables2.py', 'seed0', 'summary_seed0_seed1_seed2_seed3_seed4')
    Step 'Supplementary Fig. S3' 'extensions' @('figures2.py', 'seed0', 'summary_seed0_seed1_seed2_seed3_seed4', 'seed0', 'seed1', 'seed2', 'seed3', 'seed4')
    Step 'Numbers of Supplementary S22' 'extensions' @('fill_results_text.py')
    # the validation round (stage 4) ran before the extension experiments: compare its Extra Trees seed runs with them now
    Step 'Validation: Extra Trees seeds against the extension run' '.' @('paper\validation_sensitivity.py', 'et_extension')
    Step 'Validation: summary, with that comparison' '.' @('paper\validation_sensitivity.py', 'summary')
    Step 'Validation tables, with that comparison' '.' @('paper\validation_tables.py')
    # c12 reads the feature stability of the extensions
    Step 'c12 point-level errors (Supplementary Fig. S6)' 'external' @('c12_experimental_error_analysis.py')
    Step 'c13 coverage (Supplementary Table S22)' 'external' @('c13_sld_coverage.py')
    if ($CandidatesV2) {
        Step 'c16 Table 30, Supplementary Table S23, Fig. S7' 'external' @('c16_score_candidate_v2.py')
    }
    Step 'c25 Experimental diagnosis' 'external' @('c25_experimental_diagnosis.py')
    Step 'c28 replay of the residual stage (reported run)' 'external' @('c28_gczrl_correction_diagnosis.py')
    Step 'c28 replay of the residual stage (earlier run)' 'external' @('c28_gczrl_correction_diagnosis.py', '--earlier')
    Step 'c29 protocol-fixed repetition' 'external' @('c29_unique_vertices.py')
    Step 'c30 numbers of Supplementary S30 (Tables S33-S35)' 'external' @('c30_experimental_numbers.py')
}

Stage '8  Manuscript: every figure and table, PDFs, checks'
Step 'Supplementary Tables S17-S21, S32 (rows from the outputs)' '.' @('paper\supplement_table_rows.py')
Step 'Reproducibility check (68 values)' '.' @('paper\reproducibility_check.py')
if ($HaveMs) {
    Step 'Tables typed in the manuscript source, rebuilt from the outputs' '.' @('paper\typed_tables.py')
    Step 'Copy every output into manuscript/ and compile the PDFs' '.' @('paper\build_manuscript_assets.py', '--pdf')
    Step 'Numbers of the text against the outputs' '.' @('paper\check_text_numbers.py')
    Step 'Every cell of the typed tables' '.' @('paper\check_tables.py')
    Step 'Validation claims' '.' @('paper\check_validation.py')
    if ($HaveExp) {
        Step 'c14 claims of the revision' 'external' @('c14_check_resolution.py')
        if ($CandidatesV2) { Step 'c17 claims of the candidate-version-2 passages' 'external' @('c17_check_candidate_v2.py') }
        Step 'c06 every number of the Experimental passages' 'external' @('c06_check_text.py')
    }
} else {
    Say 'skipped: comparisons with the paper and the PDFs (no manuscript\main.tex; pass -Manuscript <folder>)' 'Yellow'
}
if ($HaveExp) { Step 'Unit tests (Experimental metrics)' 'external' @('-m', 'unittest', 'discover', '-s', 'tests') }
Step 'Unit tests' '.' @('-m', 'unittest', 'discover', '-s', 'tests')
if ($HaveMs) { Step 'Every figure and table of the paper: produced by this run and identical?' '.' @('scripts\check_paper_items.py') }
Step 'Every regenerated file against the committed version' '.' @('scripts\compare_outputs.py')
if ($HaveMs) { Say 'DONE: logs\paper_items_report.md lists every figure and table of the paper with its script and status' 'Green' }
else { Say 'DONE: every output produced; pass -Manuscript <folder> to compare them with the paper' 'Green' }
