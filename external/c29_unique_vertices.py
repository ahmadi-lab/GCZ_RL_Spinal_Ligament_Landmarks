"""C29 - Experimental Dataset inference with one vertex per surface point (the input format of the primary evaluation).

Finding of c28: the Experimental surfaces were passed to GCZ and GCZ-RL as triangle soups (trimesh.load(process=False) of the STL files
stores each vertex once per incident triangle: 100440-128160 entries for 16740-21360 surface points, exactly 6x), whereas the primary
evaluation reads the SpineToolkit VTK files, which store each surface point once (cases.mesh(..., "vtk")). Every quantity that counts
vertices or uses vertex neighbourhoods therefore differs from the primary protocol: the minimum-size rule of the GCZ calibrated regions
(min_keep = 64 vertices), the GCZ-RL features zone_vertex_count and the 30-nearest-neighbour normal and curvature, and the random
subsampling of the registration.

This script repeats a06 exactly (same frozen fold bundles, atlases, thresholds, fallback templates, seeds, blend weights, and correction
radii; nothing is tuned) with the duplicate vertices merged (np.unique; identical to trimesh process=True). Protocol, fixed before the
run: this run matches the input of the primary evaluation; it is reported with the original run, whatever the direction of the change.
Writes outputs/c29_unique_vertices/{predictions.csv, atlas_diagnostics.csv, zone_sizes.csv, run_record.json, protocol.txt}.
"""
from __future__ import annotations

import numpy as np
import trimesh

from common import LEVELS, OUT, out_dir
import a06_predict as a6

O = out_dir("c29_unique_vertices")
PROTOCOL = """Protocol fixed before the run (29 November 2026)
Input: Experimental surfaces with duplicate vertices merged (one vertex per surface point), as in the primary evaluation (VTK files).
Models, thresholds, atlases, seeds, blend weights, correction radii: the archived fold bundles, unchanged (a06).
Reference: the 69 candidates of b01, unchanged. Metric: c02 (code/ligament/metrics.py).
Reporting: both runs (triangle-soup input of a06 and unique-vertex input of c29) are reported, whatever the direction of the change.
"""


def external_vertices_unique():
    import json
    frame = json.loads((OUT / "a02_frame" / "frame.json").read_text())
    R, t = np.array(frame["rotation"]), np.array(frame["translation_mm"])
    out = {}
    for lv in LEVELS:
        m = trimesh.load(OUT / "a01_audit" / f"{lv}_outer_recon.stl", process=False)
        v0 = np.asarray(m.vertices, float)
        u, inv = np.unique(v0, axis=0, return_inverse=True)
        f = inv.reshape(-1)[np.asarray(m.faces)]
        assert len(v0) == 6 * len(u), (lv, len(v0), len(u))
        v = u @ R.T + t
        v.setflags(write=False)
        out[lv] = (v, f)
    return out, frame


if __name__ == "__main__":
    (O / "protocol.txt").write_text(PROTOCOL, encoding="utf-8")
    a6.O = O
    a6.external_vertices = external_vertices_unique
    a6.main()
