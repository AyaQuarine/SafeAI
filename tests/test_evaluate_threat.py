import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluate_threat import evaluate


EMOTIONS = (
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
)


class ThreatEvaluationTests(unittest.TestCase):
    def test_evaluates_held_out_groups(self):
        rows = []
        for group in range(8):
            for sample in range(3):
                emotion = "angry" if group >= 4 else "calm"
                label = "threatening" if group >= 4 else "benign"
                probabilities = {
                    item: 1.0 if item == emotion else 0.0
                    for item in EMOTIONS
                }
                rows.append(
                    {
                        "recording_id": f"{group}-{sample}",
                        "group_id": f"group-{group}",
                        "observed_label": label,
                        "annotator_1": label,
                        "annotator_2": label,
                        **probabilities,
                    }
                )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            result = evaluate(path)

        self.assertEqual(result["groups_total"], 8)
        self.assertGreater(result["groups_test"], 0)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertIn("research-only", result["status"])

    def test_rejects_unresolved_annotator_disagreement(self):
        probabilities = {
            emotion: 1.0 if emotion == "calm" else 0.0
            for emotion in EMOTIONS
        }
        row = {
            "recording_id": "recording-1",
            "group_id": "group-1",
            "observed_label": "benign",
            "annotator_1": "benign",
            "annotator_2": "confrontational",
            **probabilities,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.csv"
            pd.DataFrame([row]).to_csv(path, index=False)
            with self.assertRaisesRegex(
                ValueError,
                "Annotators disagree",
            ):
                evaluate(path)


if __name__ == "__main__":
    unittest.main()
