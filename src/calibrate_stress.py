from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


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


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    required = {"participant", "stress_score", *EMOTIONS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    probabilities = frame[list(EMOTIONS)].to_numpy(dtype=float)
    targets = frame["stress_score"].to_numpy(dtype=float)
    groups = frame["participant"].to_numpy()

    if (
        not np.isfinite(probabilities).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Probabilities and stress scores must be finite")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Emotion probabilities must be between 0 and 1")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=0.01):
        raise ValueError("Emotion probabilities must sum to 1")
    if np.any(targets < 0) or np.any(targets > 100):
        raise ValueError("Stress scores must be between 0 and 100")
    if len(np.unique(groups)) < 2:
        raise ValueError("At least two participants are required")

    return probabilities, targets, groups


def calibrate(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    fitted = lsq_linear(
        probabilities,
        targets / 100,
        bounds=(0, 1),
        method="bvls",
    )
    if not fitted.success:
        raise RuntimeError(f"Calibration failed: {fitted.message}")
    return fitted.x


def evaluate(path: Path) -> dict[str, object]:
    probabilities, targets, groups = load_dataset(path)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42,
    )
    train_indices, test_indices = next(
        splitter.split(probabilities, targets, groups)
    )

    weights = calibrate(
        probabilities[train_indices],
        targets[train_indices],
    )
    predictions = probabilities[test_indices] @ weights * 100

    return {
        "participants_total": int(len(np.unique(groups))),
        "participants_train": int(
            len(np.unique(groups[train_indices]))
        ),
        "participants_test": int(
            len(np.unique(groups[test_indices]))
        ),
        "samples_train": int(len(train_indices)),
        "samples_test": int(len(test_indices)),
        "weights": {
            emotion: round(float(weight), 6)
            for emotion, weight in zip(EMOTIONS, weights)
        },
        "test_mae": round(
            float(mean_absolute_error(targets[test_indices], predictions)),
            4,
        ),
        "test_r2": round(
            float(r2_score(targets[test_indices], predictions)),
            4,
        ),
        "status": (
            "candidate-only: review and validate before replacing "
            "the documented heuristic weights"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate candidate stress weights from labeled emotion "
            "probabilities."
        )
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help=(
            "CSV with participant, stress_score, and one column per "
            "emotion probability"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path",
    )
    args = parser.parse_args()

    result = evaluate(args.csv_path)
    rendered = json.dumps(result, indent=2)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
