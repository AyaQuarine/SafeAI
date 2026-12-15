import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate_stress import calibrate, evaluate


class StressCalibrationTests(unittest.TestCase):
    def test_calibrate_recovers_bounded_weights(self):
        probabilities = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )
        targets = np.array(
            [25, 10, 5, 65, 95, 90, 75, 45],
            dtype=float,
        )

        weights = calibrate(probabilities, targets)

        np.testing.assert_allclose(
            weights,
            targets / 100,
            atol=1e-8,
        )

    def test_evaluate_reports_participant_independent_split(self):
        rows = []
        emotions = (
            "neutral",
            "calm",
            "happy",
            "sad",
            "angry",
            "fearful",
            "disgust",
            "surprised",
        )
        for participant in range(8):
            for _ in range(3):
                probabilities = np.zeros(8)
                probabilities[participant % 8] = 1
                rows.append(
                    {
                        "participant": participant,
                        "stress_score": 20 + participant * 8,
                        **{
                            emotion: probability
                            for emotion, probability in zip(
                                emotions,
                                probabilities,
                            )
                        },
                    }
                )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stress.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            result = evaluate(path)

        self.assertEqual(result["participants_total"], 8)
        self.assertEqual(result["participants_train"], 6)
        self.assertEqual(result["participants_test"], 2)
        self.assertIn("candidate-only", result["status"])


if __name__ == "__main__":
    unittest.main()
