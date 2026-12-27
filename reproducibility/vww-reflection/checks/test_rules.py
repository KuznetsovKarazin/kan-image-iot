import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import decisions, thresholds, width


class Checks(unittest.TestCase):
    def test_exact_grid(self):
        points = np.arange(17) / 16
        p, q = np.array(list(product(points, repeat=2))).T
        for t in points:
            for w in [-1, 0, 0.0625, 0.125, 0.25, 0.5, 1.0]:
                avg = (p + q) / 2 >= t
                for policy in ["margin", "entropy", "exact"]:
                    a, b, g, h = decisions(p, q, t, policy, w)
                    np.testing.assert_array_equal(a, np.where(g, avg, p >= t))
                    np.testing.assert_array_equal(b, np.where(h, avg, q >= t))
                    self.assertTrue(np.all((a == avg) | (b == avg)))
                    if policy == "margin":
                        np.testing.assert_array_equal(
                            a != b,
                            ((p >= t) != (q >= t))
                            & (np.minimum(abs(p - t), abs(q - t)) > w),
                        )
                    if policy == "exact":
                        np.testing.assert_array_equal(a, avg)
                        np.testing.assert_array_equal(b, avg)

    def test_ties(self):
        v = np.array([0.5, 0.1, 0.5, 0.5])
        t = thresholds(v, np.array([1, 0, 1, 0]))
        self.assertEqual(t["val_F1"], 0.5)
        self.assertGreater(t["val_FPR05"], 0.5)
        self.assertEqual(width(v, 0.5, "margin", 0), -1)
        self.assertEqual(width(v, 0.5, "margin", 100), 1)

    def test_orientation(self):
        for x in [np.arange(30).reshape(2, 5, 3), np.zeros((2, 5, 3))]:
            r = x[:, ::-1]
            self.assertEqual(
                min(x.tobytes(), r.tobytes()), min(r.tobytes(), r[:, ::-1].tobytes())
            )


if __name__ == "__main__":
    unittest.main()
