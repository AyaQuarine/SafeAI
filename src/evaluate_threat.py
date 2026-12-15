from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from src.threat import assess_threat


LABELS = ("benign", "confrontational", "disruptive", "threatening")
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


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "recording_id",
        "group_id",
        "observed_label",
        "annotator_1",
        "annotator_2",
        *EMOTIONS,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    if frame[list(required)].isnull().any().any():
        raise ValueError("Required columns cannot contain missing values")
    if frame["recording_id"].duplicated().any():
        raise ValueError("recording_id values must be unique")
    if frame["group_id"].isnull().any():
        raise ValueError("group_id values cannot be empty")

    invalid_labels = set(frame["observed_label"]) - set(LABELS)
    if invalid_labels:
        raise ValueError(
            "Invalid observed_label values: "
            + ", ".join(sorted(invalid_labels))
        )

    disagreement = frame["annotator_1"] != frame["annotator_2"]
    if disagreement.any():
        raise ValueError(
            "Annotators disagree; resolve disagreements before evaluation"
        )

    probabilities = frame[list(EMOTIONS)].to_numpy(dtype=float)
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError("Emotion probabilities must be finite values from 0 to 1")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=0.01):
        raise ValueError("Emotion probabilities must sum to 1")

    return frame


def evaluate(path: Path, threshold: float = 50.0) -> dict[str, object]:
    if not 0 <= threshold <= 100:
        raise ValueError("threshold must be between 0 and 100")

    frame = load_dataset(path)
    groups = frame["group_id"].to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("At least two group_id values are required")

    scores = []
    for _, row in frame.iterrows():
        probabilities = {
            emotion: float(row[emotion])
            for emotion in EMOTIONS
        }
        scores.append(assess_threat(probabilities)["score"])

    frame = frame.copy()
    frame["threat_score"] = scores
    frame["predicted_positive"] = frame["threat_score"] >= threshold
    frame["actual_positive"] = frame["observed_label"].isin(
        ("disruptive", "threatening")
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42,
    )
    _, test_indices = next(
        splitter.split(
            frame,
            frame["actual_positive"],
            groups,
        )
    )
    test = frame.iloc[test_indices]

    actual = test["actual_positive"].to_numpy()
    predicted = test["predicted_positive"].to_numpy()
    scores_test = test["threat_score"].to_numpy()
    true_negative, false_positive, false_negative, true_positive = (
        confusion_matrix(actual, predicted, labels=(False, True)).ravel()
    )

    metrics = {
        "threshold": threshold,
        "groups_total": int(len(np.unique(groups))),
        "groups_test": int(len(np.unique(test["group_id"]))),
        "samples_test": int(len(test)),
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(actual, predicted)),
            4,
        ),
        "precision": round(
            float(precision_score(actual, predicted, zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(actual, predicted, zero_division=0)),
            4,
        ),
        "false_alarm_rate": round(
            float(false_positive / (false_positive + true_negative)),
            4,
        ),
        "missed_event_rate": round(
            float(false_negative / (false_negative + true_positive)),
            4,
        ),
        "roc_auc": round(float(roc_auc_score(actual, scores_test)), 4),
        "confusion_matrix": {
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        },
        "status": (
            "research-only: no operational action should be taken "
            "from these results"
        ),
    }

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the threat-risk heuristic on annotated recordings."
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Controlled evaluation dataset",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Score threshold for a positive prediction",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path",
    )
    args = parser.parse_args()

    result = evaluate(args.csv_path, args.threshold)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
