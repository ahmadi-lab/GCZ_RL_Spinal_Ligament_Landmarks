"""C01b - Diagnostic only: why the released SLD stops in its CL detection on the Experimental Dataset. The SpineLib
function vtk_convenience.get_contact_polydata is wrapped by a logger that records the number of points of its two
input regions (articular process surfaces from the shape decomposition) and of its output, then calls the original
function unchanged. Nothing in SpineLib is modified and no result of this run is used for scoring.
Also records, for every vertebra, the number of points of each region of the shape decomposition."""
from __future__ import annotations

import json
import sys

import numpy as np
import trimesh

from common import BASE, FINAL, EXTENSIONS_DIR, EXTENSIONS_OUT, MS_DIR, LEVELS, OUT, out_dir, write_json

sys.path.insert(0, str(BASE / "code" / "ligament"))
import sld_official  # noqa: E402

O = out_dir("c01_sld")


def main():
    SpineLib, conv, _ = sld_official._load_spinelib(True)
    log = []
    orig = conv.get_contact_polydata

    def wrapped(a, b):
        na = a.GetNumberOfPoints() if a is not None else None
        nb = b.GetNumberOfPoints() if b is not None else None
        out = orig(a, b)
        log.append({"input_1_points": na, "input_2_points": nb,
                    "output_points": (out.GetNumberOfPoints() if out is not None and out.GetPoints() is not None else 0)})
        return out

    conv.get_contact_polydata = wrapped
    SpineLib.LigamentLandmarks.__init__.__globals__["conv"] = conv
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R0, t0 = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    meshes = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        meshes[lv] = (np.asarray(m.vertices, float) @ R0.T + t0, np.asarray(m.faces, np.int64))
    out = sld_official.run_subject(meshes, medial=True)
    diag = out.pop("_diag")
    res = {"contact_calls": log, "sld_errors": diag["errors"], "landmark_keys_per_level": diag.get("keys"),
           "classes_with_output": {lv: sorted(k for k, v in out[lv].items() if v is not None) for lv in LEVELS}}
    write_json(O / "sld_failure_diagnosis.json", res)
    print(json.dumps(res, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
