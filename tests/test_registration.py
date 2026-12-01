"""Tests of the rigid registration and coordinate transformations (gcz.icp, gcz.apply) and of the reproducibility of the
archived registrations. The data-dependent tests run only when the SpineToolkit data are available (GCZRL_RAW_ROOT)."""
import json
import os
import pickle
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code" / "ligament"))
import gcz  # noqa: E402


def rot(ax, ay, az):
    cx, cy, cz, sx, sy, sz = np.cos(ax), np.cos(ay), np.cos(az), np.sin(ax), np.sin(ay), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


class TestTransforms(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(7)
        self.src = g.normal(size=(3000, 3)) * np.array([20.0, 12.0, 8.0])          # anisotropic cloud, unique pose

    def test_apply_matches_matrix_form(self):
        r, t = rot(0.1, -0.2, 0.3), np.array([1.0, -2.0, 3.0])
        np.testing.assert_allclose(gcz.apply(r, t, self.src), self.src @ r.T + t, atol=1e-12)

    def test_icp_recovers_known_rigid_transform(self):
        r, t = rot(0.05, -0.04, 0.03), np.array([2.0, -1.5, 0.5])
        tgt = self.src @ r.T + t
        r2, t2 = gcz.icp(self.src, tgt, n_sub=2000, max_iter=100, tol=1e-12, seed=1)
        np.testing.assert_allclose(r2, r, atol=1e-6)
        np.testing.assert_allclose(t2, t, atol=1e-5)
        self.assertAlmostEqual(np.linalg.det(r2), 1.0, places=10)

    def test_icp_accumulated_transform_maps_source(self):
        """The returned (R, t) is the composition of all iterations: applying it equals the final aligned source."""
        tgt = self.src @ rot(0.02, 0.01, -0.03).T + np.array([0.5, 0.2, -0.4])
        r, t = gcz.icp(self.src, tgt, n_sub=1500, max_iter=30, tol=0, seed=3)
        moved = gcz.apply(r, t, self.src)
        self.assertLess(float(np.linalg.norm(moved - tgt, axis=1).mean()), 1e-3)

    def test_icp_repeatable_with_same_seed(self):
        tgt = self.src @ rot(0.03, 0.02, 0.01).T + 1.0
        a = gcz.icp(self.src, tgt, n_sub=1200, max_iter=40, tol=1e-5, seed=11)
        b = gcz.icp(self.src, tgt, n_sub=1200, max_iter=40, tol=1e-5, seed=11)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


@unittest.skipUnless(Path(os.environ.get("GCZRL_RAW_ROOT", REPO / "dataset" / "raw")).exists(), "SpineToolkit data not available")
class TestArchivedRegistrations(unittest.TestCase):
    def test_full_icp_from_archived_atlas_reproduces_archived_points(self):
        """For S03 L1 (fold holding out S03), full ICP from the archived atlas with the archived seed regenerates the archived GCZ points."""
        sys.path.insert(0, str(REPO / "part2_patient_loso_14"))
        import cases
        import run_part2
        geo = pickle.loads((REPO / "part2_patient_loso_14" / "checkpoints" / "fold_held_S03_gcz.pkl").read_bytes())
        key = ("Verse581", "L1")
        atlas_code = geo["test_atlas"][key].split()[0]
        train = run_part2.keys_of([s for s in run_part2.COHORT if s != "Verse581"])
        zone = cases.train_dict(train, run_part2.SURFACE)
        thr = gcz.build_thresholds(zone)
        ref = next(k for k in train if k[1] == "L3")
        fb = gcz.build_fallback_template(zone, ref, dict(n_sub=5000, max_iter=100, tol=1e-6, seed=42))
        codes = {"S01": "Verse005", "S02": "Verse561", "S03": "Verse581"}
        ak = (codes[atlas_code.split("_")[0]], atlas_code.split("_")[1])
        av, ag = cases.mesh(*ak, run_part2.SURFACE), cases.landmarks(*ak)
        v = cases.mesh(*key, run_part2.SURFACE)
        s = 1000 + run_part2.keys_of(["Verse581"]).index(key)
        r, t = gcz.icp(av, v, n_sub=5000, max_iter=150, tol=1e-6, seed=200 + s)
        pred = gcz.predict_from_alignment(v, r, t, av, ag, thr, fb, third_fallback=True)
        for lig, pts in geo["test_gcz"][key].items():
            np.testing.assert_allclose(pred[lig], pts, atol=1e-9)

    def test_registration_log_consistent(self):
        p = REPO / "paper" / "outputs" / "registration_audit" / "registration_log_summary.json"
        if not p.exists():
            self.skipTest("run paper/registration_audit.py log first")
        s = json.loads(p.read_text())
        self.assertEqual(s["same_atlas_points_identical"], s["same_atlas"])


if __name__ == "__main__":
    unittest.main()
