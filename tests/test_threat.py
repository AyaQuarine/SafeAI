import unittest

from src.threat import assess_threat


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


class ThreatAssessmentTests(unittest.TestCase):
    def test_angry_recording_produces_human_escalation_review(self):
        probabilities = {
            emotion: 1.0 if emotion == "angry" else 0.0
            for emotion in EMOTIONS
        }

        result = assess_threat(probabilities)

        self.assertEqual(result["score"], 95.0)
        self.assertEqual(result["action_tier"], "human_escalation_review")
        self.assertEqual(result["confidence"], 1.0)
        self.assertEqual(result["uncertainty"], 0.0)

    def test_uniform_probabilities_are_uncertain(self):
        probabilities = {
            emotion: 0.125
            for emotion in EMOTIONS
        }

        result = assess_threat(probabilities)

        self.assertEqual(result["score"], 47.8)
        self.assertEqual(result["action_tier"], "log_and_review")
        self.assertEqual(result["confidence"], 0.125)
        self.assertEqual(result["uncertainty"], 1.0)

    def test_rejects_invalid_probabilities(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid emotion probabilities",
        ):
            assess_threat({"angry": 1.0})


if __name__ == "__main__":
    unittest.main()
