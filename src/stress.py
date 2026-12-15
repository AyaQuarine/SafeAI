from __future__ import annotations

from collections.abc import Mapping
import math


EMOTION_STRESS_WEIGHTS = {
    "neutral": 0.25,
    "calm": 0.10,
    "happy": 0.05,
    "sad": 0.65,
    "angry": 0.95,
    "fearful": 0.90,
    "disgust": 0.75,
    "surprised": 0.45,
}


def stress_level(score: float) -> str:
    if score < 25:
        return "low"
    if score < 50:
        return "moderate"
    if score < 75:
        return "elevated"
    return "high"


def approximate_stress(
    probabilities: Mapping[str, float],
) -> dict[str, float | str]:
    missing_emotions = set(EMOTION_STRESS_WEIGHTS) - set(probabilities)
    if missing_emotions:
        raise ValueError(
            "Missing emotion probabilities: "
            + ", ".join(sorted(missing_emotions))
        )

    unexpected_emotions = set(probabilities) - set(
        EMOTION_STRESS_WEIGHTS
    )
    if unexpected_emotions:
        raise ValueError(
            "Unexpected emotions: "
            + ", ".join(sorted(unexpected_emotions))
        )

    values = []
    for emotion, probability in probabilities.items():
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or probability < 0
        ):
            raise ValueError(
                f"Invalid probability for emotion '{emotion}'"
            )
        values.append(float(probability))

    if not math.isclose(sum(values), 1.0, abs_tol=0.01):
        raise ValueError("Emotion probabilities must sum to 1")

    score = round(
        sum(
            probability * EMOTION_STRESS_WEIGHTS[emotion] * 100
            for emotion, probability in probabilities.items()
        ),
        1,
    )

    return {
        "score": score,
        "level": stress_level(score),
        "method": "probability-weighted emotion estimate",
    }
