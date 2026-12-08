"""Small, self-contained checks for Part D. Fixtures are for tests only."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate as d


class RecordingModel:
    """Record the actual model inputs and emit fixed class predictions."""

    def __init__(self, class_ids):
        self.class_ids = class_ids
        self.inputs = []

    def __call__(self, batch, *, training):
        if training:
            raise AssertionError("Evaluation must run with training=False")
        self.inputs.append(batch.copy())
        return np.eye(2)[self.class_ids][:len(batch)]


class EvaluationTests(unittest.TestCase):
    """Verify paired inputs, result logic, and failure handling."""

    def test_accuracy(self):
        self.assertEqual(d.accuracy_pct(3, 4), 75.0)
        self.assertEqual(d.accuracy_pct(0, 4), 0.0)
        with self.assertRaisesRegex(ValueError, "positive total"):
            d.accuracy_pct(0, 0)

    def test_outcomes(self):
        self.assertEqual(d.classify_outcome(False, True), "Corrected Error")
        self.assertEqual(d.classify_outcome(True, False), "New Error")
        self.assertEqual(d.classify_outcome(True, True), "Both Correct")
        self.assertEqual(d.classify_outcome(False, False), "Both Wrong")

    def test_brightness(self):
        rgb = np.array([0, 0.5, 1], dtype=np.float32)
        self.assertIs(d.apply_brightness(rgb, 100), rgb)
        np.testing.assert_allclose(d.apply_brightness(rgb, 70), [0, 0.35, 0.7])
        np.testing.assert_allclose(d.apply_brightness(rgb, 50), [0, 0.25, 0.5])
        self.assertEqual(d.apply_brightness(rgb, 70).dtype, np.float32)
        np.testing.assert_array_equal(rgb, [0, 0.5, 1])
        with self.assertRaisesRegex(ValueError, "Brightness"):
            d.apply_brightness(rgb, 90)

    def test_paired_predictions_summaries_and_csv_exports(self):
        records = [d.ImageRecord(f"{i}.ppm", Path(f"{i}.ppm"), 0) for i in range(5)]
        baseline = RecordingModel([0, 1, 1, 0, 1])
        augmented = RecordingModel([0, 0, 0, 1, 1])
        seen = []

        def preprocess(path):
            seen.append(path)
            return np.full((2, 2, 3), (int(path.stem) + 1) / 5, dtype=np.float32)

        predictions = d.evaluate_pairs(records, preprocess, (baseline, augmented),
                                       {0: "Stop", 1: "Yield"}, "test", batch_size=5)
        self.assertEqual(seen, [record.path for record in records])
        self.assertEqual(len(baseline.inputs), 3)
        self.assertEqual(len(augmented.inputs), 3)
        for index, level in enumerate(d.BRIGHTNESS_LEVELS):
            np.testing.assert_array_equal(baseline.inputs[index], augmented.inputs[index])
            np.testing.assert_allclose(baseline.inputs[index][:, 0, 0, 0],
                                       np.arange(1, 6) / 5 * level / 100)
        self.assertEqual(len(predictions), 15)
        self.assertEqual(len({(r["image_path"], r["brightness_pct"]) for r in predictions}), 15)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            accuracy, errors = d.export_results(output, predictions, records, preprocess, "test")
            for filename, fields, count in (
                ("predictions.csv", d.PREDICTION_FIELDS, 15),
                ("accuracy_summary.csv", d.ACCURACY_FIELDS, 6),
                ("error_analysis.csv", d.ERROR_FIELDS, 3),
            ):
                with (output / filename).open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(tuple(reader.fieldnames), fields)
                    self.assertEqual(len(list(reader)), count)
            self.assertEqual(len(list((output / "error_examples").glob("*.png"))), 9)

        self.assertEqual([r["accuracy_pct"] for r in accuracy], [40.0, 60.0] * 3)
        for row in errors:
            self.assertEqual([row[key] for key in d.OUTCOME_COLUMNS], [1, 2, 1, 1])
            self.assertEqual(row["corrected_errors"] - row["new_errors"],
                             row["augmented_correct"] - row["baseline_correct"])
        with self.assertRaisesRegex(ValueError, "repeated prediction"):
            d.summarize(predictions + [predictions[0]], records, "test")
        with self.assertRaisesRegex(ValueError, "Missing predictions"):
            d.summarize(predictions[:-1], records, "test")

    def test_missing_file_and_test_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(FileNotFoundError, "missing.keras"):
                d.find_input(root, "missing.keras")
            with self.assertRaisesRegex(FileNotFoundError, "missing.ppm"):
                d.resolve_records({"missing.ppm": 0}, root)
            with self.assertRaisesRegex(ValueError, "Test and val overlap"):
                d.verify_test_manifest({"train": {"train.ppm": 0}, "val": {"test.ppm": 0},
                                        "test": {"test.ppm": 0}}, {0: "Stop"}, root)

    def test_exact_training_copy_is_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            training = root / "GTSRB" / "Final_Training" / "Images" / "00000"
            training.mkdir(parents=True)
            (training / "train.ppm").write_bytes(b"duplicate")
            records = [d.ImageRecord(name, root / name, 0) for name in ("a.ppm", "b.ppm")]
            records[0].path.write_bytes(b"duplicate")
            records[1].path.write_bytes(b"unique")
            with patch.object(d, "OFFICIAL_TRAIN_COUNT", 1):
                self.assertEqual(d.exclude_training_duplicates(records, root), records[1:])


if __name__ == "__main__":
    unittest.main()
