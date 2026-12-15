from __future__ import annotations

from collections.abc import Mapping
import math


THREAT_WEIGHTS = {
    "neutral": 0.20,
    "calm": 0.05,
    "happy": 0.02,
    "sad": 0.55,
    "angry": 0.95,
    "fearful": 0.90,
    "disgust": 0.70,
    "surprised": 0.45,
}

ACTION_TIERS = (
    (25, "no_action"),
    (50, "log_and_review"),
    (75, "notify_operator"),
    (101, "human_escalation_review"),
)


def _validate_probabilities(
    probabilities: Mapping[str, float],
) -> list[float]:
    if set(probabilities) != set(THREAT_WEIGHTS):
        missing = set(THREAT_WEIGHTS) - set(probabilities)
        unexpected = set(probabilities) - set(THREAT_WEIGHTS)
        details = []
        if missing:
            details.append(
                "missing: " + ", ".join(sorted(missing))
            )
        if unexpected:
            details.append(
                "unexpected: " + ", ".join(sorted(unexpected))
            )
        raise ValueError("Invalid emotion probabilities (" + "; ".join(details) + ")")

    values = []
    for emotion, probability in probabilities.items():
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or probability < 0
            or probability > 1
        ):
            raise ValueError(
                f"Invalid probability for emotion '{emotion}'"
            )
        values.append(float(probability))

    if not math.isclose(sum(values), 1.0, abs_tol=0.01):
        raise ValueError("Emotion probabilities must sum to 1")

    return values


def threat_tier(score: float) -> str:
    for threshold, tier in ACTION_TIERS:
        if score < threshold:
            return tier
    raise ValueError("Threat score must be between 0 and 100")


def assess_threat(
    probabilities: Mapping[str, float],
) -> dict[str, float | str]:
    values = _validate_probabilities(probabilities)
    score = round(
        sum(
            probability * THREAT_WEIGHTS[emotion] * 100
            for emotion, probability in probabilities.items()
        ),
        1,
    )
    confidence = round(max(values), 4)
    entropy = -sum(
        probability * math.log(probability)
        for probability in values
        if probability > 0
    )
    normalized_uncertainty = round(
        entropy / math.log(len(values)),
        4,
    )

    return {
        "score": score,
        "level": threat_tier(score),
        "confidence": confidence,
        "uncertainty": normalized_uncertainty,
        "action_tier": threat_tier(score),
        "method": "probability-weighted threat-risk heuristic",
        "disclaimer": (
            "This is not proof of danger or intent. It is a "
            "human-reviewed risk indicator based on vocal emotion."
        ),
    }
