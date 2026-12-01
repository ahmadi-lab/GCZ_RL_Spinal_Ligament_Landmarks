# SLD in its intended environment (3D Slicer 5.12.4 with SlicerVMTK)

SLD (Blomenkamp et al., ISBI 2026) is the comparator of the paper. Its released implementation is part of the SpineToolkit
extension of 3D Slicer (VisSim-UniKO/SpineToolkit, commit `62f39cffdc3957f2de35b5647c4e7bc9c79f9d28`) and computes centerlines
with the SlicerVMTK extension. The SLD numbers of the paper come from this implementation run inside 3D Slicer. An earlier version
of the analysis ran the same SpineLib code outside Slicer, with a cross-section approximation of the VMTK centerline
(`code/third_party/slicer_stub/`); that run is kept for comparison and is labelled as such everywhere. SpineToolkit carries no
licence, so neither SpineToolkit nor SpineLib is redistributed here; both are fetched at the pinned commit.

## Environment

| Component | Version |
|---|---|
| 3D Slicer | 5.12.4 (revision 34645), Windows installer `Slicer-5.12.4-win-amd64.exe`, SHA-512 `5ba320cb67f0acdaacf0a31380e9cf3b…d68efba0f4c6045c` |
| Slicer extensions | ExtraMarkups, SlicerIGSIO, SlicerIGT, SlicerVMTK (SpineLib installs SlicerIGT and SlicerVMTK; the Extensions Manager installed the other two together with them) |
| SpineToolkit | commit `62f39cf`; source archive SHA-256 `5c46831fa6ae7a9e3ef479f5d69af76888617b60a2853fee2663a75094575add` |
| Python packages in Slicer's Python | open3d 0.20.0, pyACVD 0.5.0, PyVista 0.49.3, scikit-spatial 7.2.0, scikit-learn 1.9.1, NumPy 1.26.4, SciPy 1.17.1 (from `SpineLib/requirements.txt`, which pins only scikit-spatial) |

## Steps

```powershell
# 1. Install 3D Slicer 5.12.4 and check the installer checksum (Get-FileHash -Algorithm SHA512).
# 2. Fetch SpineToolkit at the pinned commit (the whole extension, not only SpineLib):
#    https://github.com/VisSim-UniKO/SpineToolkit/archive/62f39cffdc3957f2de35b5647c4e7bc9c79f9d28.zip
$env:GCZRL_SPINETOOLKIT = "<folder of the extracted SpineToolkit checkout>"
# 3. Install what SpineLib installs on import (requirements, wxPython, SlicerIGT, SlicerVMTK), without its automatic restart:
& "<Slicer>\Slicer.exe" --no-main-window --no-splash --python-script external\sld_slicer\slicer_setup.py
# 4. Write the job files for this machine (primary evaluation; Experimental Dataset if its surfaces are present):
python external\sld_slicer\make_jobs.py
# 5. Run SLD (about 3-4 min per subject):
$env:GCZRL_SLD_JOBS = "external\sld_slicer\jobs_expert_annotated.json"; $env:GCZRL_SLD_OUT = "external\outputs\c19_sld_slicer"
& "<Slicer>\Slicer.exe" --no-main-window --no-splash --python-script external\sld_slicer\sld_slicer_run.py
$env:GCZRL_SLD_JOBS = "external\sld_slicer\jobs_experimental.json"
& "<Slicer>\Slicer.exe" --no-main-window --no-splash --python-script external\sld_slicer\sld_slicer_run.py
# 6. Primary evaluation with the 3D Slicer SLD, and the Experimental Dataset:
python paper\sld_slicer_checkpoint.py        # checkpoints/sld_slicer_vmtk.pkl from the three Expert-Annotated subjects
python part2_patient_loso_14\run_part2.py     # default --sld slicer_vmtk; --sld substitute reproduces the earlier run
python external\c21_score_sld_full.py         # every SLD variant, both environments, scored with the metric code of the paper
python external\c22_sld_expert_annotated_check.py; python external\c23_sld_orientation.py; python external\c24_sld_on_surface.py
python external\c18_sld_diagnose.py; python external\c20_sld_standalone_variants.py   # diagnosis and the run outside Slicer
```

`external/sld_slicer/slicer_debug.py` runs `sld_slicer_run.py` and writes any exception to `slicer_debug_log.txt`, because 3D
Slicer in batch mode exits without a message.

## What is the original implementation, and what was adapted

| Item | Status |
|---|---|
| Remeshing (pyACVD, subdivision 3, 5000 clusters), 10 smoothing iterations, hole filling (1000), cleaning | original |
| `SpineLib.Spine(max_angle=60)`, shape decomposition without lamina, VMTK centerlines | original |
| `LigamentLandmarks` (ALL/PLL, CL, ISL, LF, ITL, SSL in one error handler), snapping to the loaded model | original; the variant `released`, used for every result of the paper |
| `LigamentDetectionLogic.run` (module class) | does not run with SpineLib of the same commit (`TypeError: Spine.__init__() got an unexpected keyword argument 'model_…`); its steps are executed unchanged by `sld_slicer_run.py` |
| `vtkIdFilter` (imported by `vtk_convenience.py`, never used; removed in VTK 9.6) | environment compatibility: an alias of the name lets the file load; no computation changes |
| Coordinate frame | surfaces loaded with coordinate system LPS, passed to the model reader as the integer constant (a text value is silently read as RAS); every model is checked point by point against the file (x and y negated); landmarks are written back in LPS |
| Variant `routine_isolation` | error handling only: each released routine in its own handler (as `external/c07_sld_steps.py`) |
| Variant `vertebra_isolation` | error handling only: each released routine applied to one vertebra (CL: one joint) at a time; LF reads the CL landmarks as released. Reported separately, with its coverage, never as the released result |

## Verification

* A second run reproduced the landmark files of the variants `released` and `vertebra_isolation` for all four datasets byte for
  byte (8 of 8; `external/outputs/c19_sld_slicer_repeat`, `c19_sld_slicer_repeat_s03`).
* The earlier run outside Slicer, recomputed, reproduces its archived output to 3e-14 mm
  (`part2_patient_loso_14/outputs/sld_substitute_archive/`).
* All SLD landmarks of the 3D Slicer run on the Experimental Dataset lie on the input surface (largest distance
  7e-14 mm; `external/c24_sld_on_surface.py`).

## Results

Expert-Annotated Dataset (14 lumbar vertebrae, leave-one-subject-out; same annotations, matching, and metrics as GCZ and GCZ-RL):

| Class | MAE outside Slicer (VMTK substitute) | MAE in 3D Slicer + SlicerVMTK |
|---|---|---|
| ALL | 1.658 | 1.543 |
| PLL | 2.445 | 2.310 |
| LF | 4.997 | 4.829 |
| ISL | 2.039 | 1.814 |
| SSL | 1.968 | 1.800 |
| ITL | 0.873 | 0.668 |
| CL | 1.591 | 1.601 |
| Macro mean | 2.224 | 2.081 |

GCZ-RL 2.150 mm, GCZ 2.879 mm. GCZ-RL minus SLD +0.069 mm (95% vertebra-level cluster bootstrap −0.315 to
0.416 mm); SLD lower in 64 of 98 vertebra–class cases (Wilcoxon p = 0.048; the cases are nested within vertebrae
and subjects). Individual landmarks of the two SLD runs differ by up to 26.5 mm, because the
centerlines enter the shape decomposition.

Experimental Dataset (five lumbar vertebrae, 69 frozen candidates, expert-guided and not physician-approved; reproducibility record, not
compared in the manuscript): as released, SLD
produced ALL and PLL only (two-class MAE 4.21 mm, against 5.59 mm for GCZ and 5.55 mm for
GCZ-RL), because the CL routine failed at the first joint (L5–L4) and the routines after it share its error handler. The cause is the
orientation SLD estimates for L5 (symmetry-plane normal about 39° from the right–left direction; at most 6.3° for the other 18
vertebrae), which empties the spinous region and separates the articular regions of L5 and L4 (`external/c23_sld_orientation.py`,
`external/c18_sld_diagnose.py`). It is a property of the released method on this geometry and was not corrected. Failing calls of
the per-vertebra variant: CL:L2-L1, CL:L5-L4, ISL:L5, ITL:L5, SSL:L5.

| Class | Released: vertebrae | Released: MAE (mm) | Per-vertebra: vertebrae | Per-vertebra: MAE (mm) | GCZ, same cases | GCZ-RL, same cases |
|---|---|---|---|---|---|---|
| ALL | 5/5 | 4.87 | 5/5 | 4.87 | 6.75 | 6.67 |
| PLL | 5/5 | 3.55 | 5/5 | 3.55 | 4.43 | 4.43 |
| LF | 0/5 | no output | 3/5 | 15.10 | 4.04 | 4.04 |
| ISL | 0/5 | no output | 4/5 | 5.46 | 3.58 | 3.68 |
| SSL | 0/5 | no output | 4/5 | 6.18 | 4.40 | 4.40 |
| ITL | 0/5 | no output | 4/5 | 8.34 | 4.93 | 7.93 |
| CL | 0/5 | no output | 4/5 | 17.68 | 10.35 | 10.35 |

Over the 28 vertebra–class cases with output of the per-vertebra variant, the mean of the class MAEs was
8.74 mm for SLD, 5.50 mm for GCZ, and 5.93 mm
for GCZ-RL. No seven-class SLD average exists on this dataset, and missing outputs are never counted as localizations.

Manuscript: Section 3.9 and Supplementary Section S29 (Expert-Annotated Dataset). On the Experimental Dataset the
manuscript compares GCZ and GCZ-RL only and discloses that SLD could not be evaluated consistently across the seven classes under the
same protocol (final comparison structure, 29 November 2026); the Experimental SLD results above are kept as reproducibility records.
