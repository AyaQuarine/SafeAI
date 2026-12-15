import unittest

from src.stress import approximate_stress


class StressApproximationTests(unittest.TestCase):
    def test_uses_all_emotion_probabilities(self):
        probabilities = {
            "neutral": 0.10,
            "calm": 0.10,
            "happy": 0.10,
            "sad": 0.10,
            "angry": 0.10,
            "fearful": 0.10,
            "disgust": 0.10,
            "surprised": 0.30,
        }

        result = approximate_stress(probabilities)

        self.assertEqual(result["score"], 50.0)
        self.assertEqual(result["level"], "elevated")

    def test_high_stress_emotions_produce_high_level(self):
        probabilities = {
            emotion: 1.0 if emotion == "angry" else 0.0
            for emotion in (
                "neutral",
                "calm",
                "happy",
                "sad",
                "angry",
                "fearful",
                "disgust",
                "surprised",
            )
        }

        result = approximate_stress(probabilities)

        self.assertEqual(result["score"], 95.0)
        self.assertEqual(result["level"], "high")

    def test_rejects_incomplete_probabilities(self):
        with self.assertRaisesRegex(
            ValueError,
            "Missing emotion probabilities",
        ):
            approximate_stress({"angry": 1.0})

    def test_rejects_invalid_probability_total(self):
        probabilities = {
            emotion: 0.0
            for emotion in (
                "neutral",
                "calm",
                "happy",
                "sad",
                "angry",
                "fearful",
                "disgust",
                "surprised",
            )
        }

        with self.assertRaisesRegex(
            ValueError,
            "must sum to 1",
        ):
            approximate_stress(probabilities)


if __name__ == "__main__":
    unittest.main()
