"""Write the job files of sld_slicer_run.py for this machine (plain Python, outside 3D Slicer).

  jobs_expert_annotated.json  the 14 lumbar vertebrae of the primary evaluation (VTK surfaces of the SpineToolkit data release)
  jobs_experimental.json      the five outer surfaces of the Experimental Dataset (STL, written by external/a01_audit_ansys.py)

Environment: GCZRL_RAW_ROOT (folder VerSe_Ligaments_GT of scripts/fetch_data.py; default dataset/raw/VerSe_Ligaments_GT of the
repository) and GCZRL_EXT_OUT (outputs of external/, default external/outputs). The Experimental surfaces are not redistributed.
Variants: released and vertebra_isolation for both, plus routine_isolation (as in the paper)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW = Path(os.environ.get("GCZRL_RAW_ROOT", REPO / "dataset" / "raw"))
RAW = RAW / "VerSe_Ligaments_GT" if (RAW / "VerSe_Ligaments_GT").exists() else RAW
EXT = Path(os.environ.get("GCZRL_EXT_OUT", REPO / "external" / "outputs"))
COHORT = {"Verse005": ["L1", "L2", "L3", "L4", "L5"], "Verse561": ["L1", "L2", "L3", "L4"], "Verse581": ["L1", "L2", "L3", "L4", "L5"]}
VARIANTS = ["released", "routine_isolation", "vertebra_isolation"]


def main():
    ea = [{"name": s, "files": {lv: str(RAW / s / f"{s}_{lv}.vtk") for lv in lv_}, "variants": VARIANTS} for s, lv_ in COHORT.items()]
    ex = [{"name": "Experimental", "files": {lv: str(EXT / "a01_audit" / f"{lv}_outer_recon.stl") for lv in ("L1", "L2", "L3", "L4", "L5")},
           "variants": VARIANTS}]
    for name, jobs in (("jobs_expert_annotated.json", ea), ("jobs_experimental.json", ex)):
        missing = [f for j in jobs for f in j["files"].values() if not Path(f).exists()]
        (HERE / name).write_text(json.dumps(jobs, indent=1), encoding="utf-8")
        print(name, "written", f"({len(missing)} input files missing)" if missing else "")


if __name__ == "__main__":
    main()
