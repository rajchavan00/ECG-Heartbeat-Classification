"""Run with python -m unittest -v. Artifact tests use committed aggregate reports."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from evaluate import metrics
from prepare import REPORT, TASKS, WORK, read, keys, deduplicate
from select_models import adjust, fast_f1


def get(stem):
    return json.loads((REPORT / f"{stem}.json").read_text())


class TestPipeline(unittest.TestCase):
    def test_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            for width, last in [(187, 0), (188, 2), (188, np.inf), (188, 0.5)]:
                np.savetxt(path, [[0] * (width - 1) + [last]], delimiter=",")
                with self.assertRaises(ValueError):
                    read(path, 2)

    def test_duplicates_and_conflicts(self):
        x, y, counts = deduplicate(
            np.array([[0], [0], [1], [1], [2]]), np.array([0, 0, 0, 1, 1])
        )
        self.assertEqual(counts, dict(duplicate_rows=1, conflicting_rows=2))
        self.assertEqual(x.ravel().tolist(), [0, 2])
        self.assertEqual(y.tolist(), [0, 1])

    def test_metric_conventions(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.2, 0.8]])
        res = metrics(y, p)
        self.assertEqual(res["cm"], [[1, 1], [0, 2]])
        self.assertEqual(res["per_class"][1]["specificity"], 0.5)
        self.assertAlmostEqual(
            res["metrics"]["macro_f1"], f1_score(y, p.argmax(1), average="macro")
        )
        self.assertAlmostEqual(res["metrics"]["macro_f1"], fast_f1(y, p.argmax(1), 2))
        np.testing.assert_allclose(adjust(p, [1, 2]).sum(1), 1)

    def test_frozen_selection(self):
        for task in TASKS:
            plan = get(task + "_selection")
            actual = get(task + "_scores")["Selected"]["validation"]["metrics"][
                "macro_f1"
            ]
            self.assertAlmostEqual(plan["val_macro_f1"], actual)
            self.assertAlmostEqual(sum(plan["weights"].values()), 1)
            candidates = get(task + "_trials") + [get(task + "_cnn")]
            self.assertGreaterEqual(actual + 1e-8, max(t["score"] for t in candidates))
            for family, trial in plan["families"].items():
                self.assertEqual(
                    trial,
                    max(
                        (r for r in candidates if r["family"] == family),
                        key=lambda r: r["score"],
                    )["id"],
                )

    def test_every_confusion_matrix(self):
        for task in TASKS:
            for model, results in get(task + "_scores").items():
                for split, row in results.items():
                    cm = np.array(row["cm"])
                    np.testing.assert_array_equal(cm.sum(1), get("data")[task][split])
                    self.assertAlmostEqual(
                        cm.trace() / cm.sum(), row["metrics"]["accuracy"]
                    )
                    self.assertTrue(
                        all(np.isfinite(v) for v in row["metrics"].values())
                    )
                    self.assertAlmostEqual(
                        np.mean([c["f1"] for c in row["per_class"]]),
                        row["metrics"]["macro_f1"],
                    )

    @unittest.skipUnless(
        (WORK / "mit_train.npz").exists(), "requires local benchmark data"
    )
    def test_split_isolation(self):
        for task in TASKS:
            seen = set()
            for split in ("train", "validation", "test"):
                ids = set(keys(np.load(WORK / f"{task}_{split}.npz")["x"]))
                self.assertFalse(seen & ids)
                seen.update(ids)

    @unittest.skipUnless(
        (WORK / "mit_cnn.pt").exists() and (WORK / "ptb_validation.npz").exists(),
        "requires fitted models and data",
    )
    def test_saved_inference(self):
        from predict import predict

        for task in TASKS:
            data = np.load(WORK / f"{task}_validation.npz")
            p = predict(task, data["x"][:32])
            self.assertEqual(p.shape, (32, len(TASKS[task])))
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            with self.assertRaises(ValueError):
                predict(task, np.zeros((1, 188)))


if __name__ == "__main__":
    unittest.main()
