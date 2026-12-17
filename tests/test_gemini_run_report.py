"""Synthetic data only. No camera, CAN or private logs."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gemini_run_report import events, read_run


class TestReport(unittest.TestCase):
    def test_discrete_events(self):
        hits, tops = events(np.array([-1., 1., 0., -1., 1., -1., 1.]),
                            np.array([.05, .02, .22, .07, .06, .03, .04]))
        self.assertEqual(hits.tolist(), [1, 6])
        self.assertEqual(tops.tolist(), [2])

    def test_validate_primary_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.csv"
            header = "t,shadow,q1,q2,q3,q4,q5,q6,bz,bvz\n"
            row = "1,0,0,0,0,0,0,0,0.3,-1\n"
            for data in ("", row.replace("1,0,", "1,1,"), row + row, row.replace("0.3", "nan")):
                p.write_text(header + data)
                with self.assertRaises(ValueError):
                    read_run(p)
            p.write_text(header + row)
            t, h, hits, tops = read_run(p)
            self.assertEqual(t.tolist(), [0])
            self.assertTrue(np.isfinite(h).all())
            self.assertEqual(len(hits) + len(tops), 0)
