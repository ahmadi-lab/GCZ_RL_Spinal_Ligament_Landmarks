"""Unit tests of the external-evaluation metrics (extmetrics.case_metrics / summarize)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401  (puts the repository code on the path)
from extmetrics import case_metrics, summarize  # noqa: E402
from metrics import pair_metrics  # noqa: E402


class TestCaseMetrics(unittest.TestCase):
    def test_zero_distance(self):
        g = np.array([[0, 0, 0], [10, 0, 0]], float)
        m, _ = case_metrics(g.copy(), g)
        self.assertEqual(m["mae_mm"], 0.0)
        self.assertEqual(m["pass2_pct"], 100.0)
        self.assertEqual(m["r2p_mean_mm"], 0.0)

    def test_missing_prediction_is_not_zero_error(self):
        m, _ = case_metrics(None, np.array([[0, 0, 0]], float))
        self.assertTrue(m["missing_prediction"])
        self.assertNotIn("mae_mm", m)
        self.assertEqual(m["ref_within_5mm_pct"], 0.0)

    def test_empty_reference(self):
        m, d = case_metrics(np.zeros((3, 3)), None)
        self.assertTrue(m["no_reference"])
        self.assertIsNone(d)

    def test_unequal_counts_match_min(self):
        g = np.array([[0, 0, 0]], float)
        p = np.array([[1, 0, 0], [5, 0, 0], [9, 0, 0]], float)
        m, _ = case_metrics(p, g)
        self.assertEqual(m["n_matched"], 1)
        self.assertAlmostEqual(m["mae_mm"], 1.0)
        self.assertAlmostEqual(m["p2r_mean_mm"], 5.0)
        self.assertEqual(m["matched_ref_coverage_pct"], 100.0)

    def test_duplicates(self):
        g = np.array([[0, 0, 0], [0, 0, 0]], float)
        p = np.array([[3, 0, 0]], float)
        m, _ = case_metrics(p, g)
        self.assertEqual(m["n_matched"], 1)
        self.assertEqual(m["matched_ref_coverage_pct"], 50.0)
        self.assertAlmostEqual(m["r2p_mean_mm"], 3.0)

    def test_frame_invariance(self):
        rng = np.random.default_rng(1)
        g, p = rng.normal(size=(6, 3)) * 10, rng.normal(size=(9, 3)) * 10
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        t = rng.normal(size=3) * 100
        a, _ = case_metrics(p, g)
        b, _ = case_metrics(p @ q.T + t, g @ q.T + t)
        for k in ("mae_mm", "r2p_mean_mm", "p2r_mean_mm", "rmse_mm"):
            self.assertAlmostEqual(a[k], b[k], places=9)

    def test_agrees_with_paper_metric(self):
        rng = np.random.default_rng(2)
        g, p = rng.normal(size=(7, 3)) * 5, rng.normal(size=(10, 3)) * 5
        a, _ = case_metrics(p, g)
        b = pair_metrics(p, g)
        self.assertAlmostEqual(a["mae_mm"], b["mae_mm"], places=12)
        self.assertAlmostEqual(a["pass5_pct"], b["pass5"], places=12)
        self.assertAlmostEqual(a["symmetric_mm"], b["symmetric_nn_mm"], places=12)

    def test_summary_missing_class(self):
        rows = []
        for lig, err in (("ALL", 1.0), ("PLL", 3.0)):
            m, _ = case_metrics(np.array([[err, 0, 0]]), np.array([[0, 0, 0]]))
            rows.append({"ligament": lig, **m})
        m, _ = case_metrics(None, np.array([[0, 0, 0]]))
        rows.append({"ligament": "LF", **m})
        s = summarize(pd.DataFrame(rows), ["ALL", "PLL", "LF", "CL"])
        self.assertAlmostEqual(s["macro_mae_mm"], 2.0)       # LF missing, CL absent: not counted as zero
        self.assertEqual(s["cases_missing_prediction"], 1)
        self.assertAlmostEqual(s["ref_within_5mm_pct"], 200 / 3)


if __name__ == "__main__":
    unittest.main()
