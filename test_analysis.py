"""Check both the numerical method and the published results without downloads."""

import json, unittest
from pathlib import Path
import numpy as np
import analyse as a

OUT = Path(__file__).parent / "results"


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.runs = json.loads((OUT / "evidence.json").read_text())

    def test_report(self):
        rows = json.loads((OUT / "summary.json").read_text())
        self.assertGreater(len(rows), 1)
        for i, (row, run) in enumerate(zip(rows, self.runs, strict=True)):
            self.assertEqual(list(row.values()), [run["label"], *run["metrics"]])
            self.assertTrue(np.isfinite(run["metrics"]).all())
            self.assertTrue(run["examples"])
            self.assertTrue((OUT / f"view-{i}.png").read_bytes().startswith(b"\x89PNG"))

    def test_method(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 5, 14))
        y = np.array([1, 4, 5])
        params = [rng.normal(0, 0.2, (14, k)) for k in (8, 8, 6)]

        def loss():
            return -np.log(a.forward(x, *params)[0][np.arange(3), y]).mean()

        for w, g in zip(params, a.gradients(x, y, *params)):
            idx = np.unravel_index(np.abs(g).argmax(), w.shape)
            w[idx] += 1e-6
            plus = loss()
            w[idx] -= 2e-6
            minus = loss()
            w[idx] += 1e-6
            self.assertAlmostEqual((plus - minus) / 2e-6, g[idx], places=6)


if __name__ == "__main__":
    unittest.main()
