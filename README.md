# Safe-AI Voice

Safe-AI Voice is a speech emotion recognition prototype that analyzes a short WAV recording and reports one of eight emotions:

`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`

The project includes:

- A FastAPI WavLM API in `src/api.py`
- A browser microphone interface in `frontend/index.html`
- A Random Forest baseline trained from acoustic features
- WavLM embedding generation and classifier training scripts
- Hyperparameter optimization for the WavLM classifier
- RAVDESS metadata and prebuilt model artifacts

## Important limitation

This is a research prototype. A prediction is a model output, not a
psychological diagnosis, proof of intent, or emergency alert.

## Integration status

The branch contains a complete research API and browser demo:

- WavLM emotion inference
- Stress approximation
- Human-reviewed threat-risk indicator
- Controlled evaluation tooling
- Automated tests and CI
- Model-card and privacy documentation

It is **not approved for operational safety, emergency, employment,
enforcement, or clinical decisions**. The threat-risk result must remain under
human review.

## Project structure

```text
safe-ai-voice/
├── data/
│   ├── metadata.csv
│   ├── wavlm_embeddings.npz
│   ├── threat_evaluation_template.csv
│   └── ravdess/Audio_Speech_Actors_01-24_16k/
├── frontend/index.html
├── models/
│   ├── random_forest.joblib
│   ├── wavlm_classifier.joblib
│   └── wavlm_optimized.joblib
├── results/
├── src/
│   ├── api.py
│   ├── prepare_data.py
│   ├── features.py
│   ├── train.py
│   ├── train_wavlm.py
│   ├── optimize_wavlm.py
│   ├── predict.py
│   ├── stress.py
│   ├── threat.py
│   ├── calibrate_stress.py
│   └── evaluate_threat.py
├── tests/
├── .github/workflows/ci.yml
├── MODEL_CARD.md
├── PRIVACY.md
├── justifications.md
└── requirements.txt
```

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The API loads the checked-in classifier and WavLM model at startup. The first
run may download `microsoft/wavlm-base`.

## Requirements

- Python 3.12
- macOS, Linux, or Windows
- A microphone for the browser interface
- Internet access on the first WavLM API or training run to download `microsoft/wavlm-base`

## Setup

Run all commands below from the repository root.

```bash
cd "/Users/hobby/Desktop/3il Courses/I3FE/Project SAFE_AI/safe-ai-voice"

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pinned direct dependencies in `requirements.txt` reproduce the documented
Python 3.12 environment. The first API or training run may download
`microsoft/wavlm-base`.

To deactivate the virtual environment later:

```bash
deactivate
```

## Run the complete web application

### 1. Start the API

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

On startup, the API loads `models/wavlm_optimized.joblib` and downloads or loads `microsoft/wavlm-base`.

Open the API documentation at:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/health

The API accepts a WAV file at `POST /predict` and limits uploads to 20 MB and 15 seconds.

The response includes a `stress` object with a score from 0 to 100 and a
`low`, `moderate`, `elevated`, or `high` level. The score is a
probability-weighted approximation derived from the eight emotion
probabilities. It is not a clinical stress assessment or diagnosis.

It also includes a `threat` object for human-reviewed threat-risk screening.
The score is not proof of danger or intent. Its action tiers are:

- `no_action`: score below 25
- `log_and_review`: score from 25 to 49.9
- `notify_operator`: score from 50 to 74.9
- `human_escalation_review`: score from 75 to 100

No automatic emergency, exclusion, or enforcement action is performed by the
application. A designated human must review any elevated result.

## API integration contract

### `POST /predict`

Send a WAV file as multipart form data:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@recording.wav"
```

Successful response:

```json
{
  "modality": "audio",
  "model": "wavlm-base",
  "predicted_emotion": "angry",
  "confidence": 0.82,
  "duration_seconds": 3.5,
  "probabilities": {
    "neutral": 0.02,
    "calm": 0.01,
    "happy": 0.01,
    "sad": 0.03,
    "angry": 0.82,
    "fearful": 0.07,
    "disgust": 0.02,
    "surprised": 0.02
  },
  "stress": {
    "score": 89.2,
    "level": "high",
    "method": "probability-weighted emotion estimate"
  },
  "threat": {
    "score": 88.6,
    "level": "human_escalation_review",
    "confidence": 0.82,
    "uncertainty": 0.3755,
    "action_tier": "human_escalation_review",
    "method": "probability-weighted threat-risk heuristic",
    "disclaimer": "This is not proof of danger or intent."
  },
  "stress_disclaimer": "This is a non-diagnostic approximation..."
}
```

`confidence` is the highest emotion probability, not a calibrated probability
of stress or danger. `uncertainty` is normalized entropy from 0 (certain) to 1
(maximum uncertainty).

### Error responses

| Status | Meaning |
|---|---|
| 400 | Not a WAV file, empty file, invalid audio, or longer than 15 seconds |
| 413 | Upload exceeds 20 MB |
| 500 | Model or inference failure |

Integrators should fail closed: do not convert an error or low-confidence
result into an alert.

### `GET /health`

Returns model-loading state:

```json
{
  "status": "ready",
  "wavlm_loaded": true,
  "classifier_loaded": true
}
```

An integration should wait for `status == "ready"` before sending prediction
requests.

## Handling threat-risk results

| Tier | Integration behavior |
|---|---|
| `no_action` | Do not alert |
| `log_and_review` | Store the result for human review if authorized |
| `notify_operator` | Notify a designated operator; require human confirmation |
| `human_escalation_review` | Route to a predefined review workflow; never act automatically |

The integration must preserve:

- recording identifier and timestamp;
- model and artifact versions;
- emotion probabilities;
- score, confidence, and uncertainty;
- the human review decision;
- the reason for any escalation.

Do not use the output for accusations, exclusion, enforcement, emergency
dispatch, employment decisions, or clinical decisions.

See [Stress approximation justification](justifications.md) for the emotion
weights, evidence, limitations, and graphical explanations.

For model risks and intended use, see [MODEL_CARD.md](MODEL_CARD.md). For
recording and deployment privacy requirements, see [PRIVACY.md](PRIVACY.md).

### 2. Start the frontend

In a second terminal, activate the same virtual environment and serve the frontend:

```bash
cd "/Users/hobby/Desktop/3il Courses/I3FE/Project SAFE_AI/safe-ai-voice"
source .venv/bin/activate
python -m http.server 5500 --directory frontend
```

Open:

- http://127.0.0.1:5500

Allow microphone access in the browser, press **Start Recording**, speak for up to 10 seconds, then press **Stop & Analyze**.

The browser interface sends its recording to `http://127.0.0.1:8000/predict`.

## Test the API with a WAV file

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@data/ravdess/Audio_Speech_Actors_01-24_16k/Actor_01/03-01-03-01-01-01-01.wav"
```

Use `-F "file=@/absolute/path/to/audio.wav"` to test another file. Only `.wav` uploads are accepted.

## Run the Random Forest baseline

Make a prediction with the existing baseline model:

```bash
python src/predict.py data/ravdess/Audio_Speech_Actors_01-24_16k/Actor_01/03-01-03-01-01-01-01.wav
```

The script prints the predicted emotion, confidence, stress approximation,
and probability for every emotion.

To retrain the baseline:

```bash
python src/prepare_data.py
python src/train.py
```

`src/train.py` performs an actor-independent split, trains `models/random_forest.joblib`, and writes:

- `results/classification_report.txt`
- `results/confusion_matrix.png`

## Train the WavLM pipeline

Generate the metadata and cached embeddings:

```bash
python src/prepare_data.py
python src/train_wavlm.py
```

`src/train_wavlm.py` creates `data/wavlm_embeddings.npz` and `models/wavlm_classifier.joblib`. The cached embeddings are reused on subsequent runs.

For hyperparameter optimization:

```bash
python src/optimize_wavlm.py
```

This compares logistic regression, linear SVM, RBF SVM, and Random Forest using group cross-validation, then saves the best model as `models/wavlm_optimized.joblib`, which is used by the API.

## Retraining notes

- `prepare_data.py` searches for RAVDESS `.wav` files and creates `data/metadata.csv`.
- Training splits are actor-independent: an actor may not appear in both training and test data.
- RAVDESS audio must be under `data/ravdess/`; the scripts recognize spoken, channel-01 files.
- Delete `data/wavlm_embeddings.npz` to force `train_wavlm.py` to regenerate all WavLM embeddings.
- WavLM training and embedding extraction can be slow on CPU. macOS Apple Silicon uses MPS during `train_wavlm.py`; the API currently runs WavLM on CPU.

## Reported baseline results

The checked-in reports show the following speaker-independent test performance:

- WavLM plus logistic regression: 52.22% accuracy
- MFCC plus Random Forest: 41.39% accuracy

These values are dataset splits and do not guarantee similar performance on live microphone recordings.

## Validate the stress approximation

The stress weights are intentionally heuristic. A labeled dataset can be used
to produce candidate weights without changing the application defaults:

```csv
participant,stress_score,neutral,calm,happy,sad,angry,fearful,disgust,surprised
participant-1,42,0.10,0.10,0.10,0.10,0.10,0.10,0.10,0.30
```

Run:

```bash
python src/calibrate_stress.py data/stress_calibration.csv \
  --output results/stress_calibration.json
```

The input must contain one row per recording, one participant identifier per
person, emotion probabilities that sum to 1, and a stress score from 0 to 100.
The script uses a participant-independent holdout and reports MAE and R².
Candidate weights are not automatically applied to the API.

## Run tests

```bash
python -m pytest -q
python -m compileall -q src tests
```

## Evaluate the threat-risk indicator on controlled recordings

Create a CSV with one row per recording and the columns shown in
`data/threat_evaluation_template.csv`:

- `recording_id`: unique recording identifier.
- `group_id`: session, actor, or source that must not appear in both splits.
- `observed_label`: `benign`, `confrontational`, `disruptive`, or
  `threatening`.
- `annotator_1` and `annotator_2`: independent labels. They must agree.
- One probability column for each of the eight emotions.

Run:

```bash
python src/evaluate_threat.py data/threat_evaluation_template.csv \
  --threshold 50 \
  --output results/threat_evaluation.json
```

The evaluation uses a group-independent holdout and reports accuracy,
balanced accuracy, precision, recall, false-alarm rate, missed-event rate,
ROC-AUC, and a confusion matrix. It is a research tool, not an operational
approval test.

## Troubleshooting

**`Classifier not found: models/wavlm_optimized.joblib`**  
Run `python src/optimize_wavlm.py`, or restore the prebuilt model file.

**`No WAV files found in data/ravdess/`**  
Verify that RAVDESS files are present under `data/ravdess/` and run `python src/prepare_data.py` from the project root.

**`ModuleNotFoundError`**  
Activate the virtual environment and install the packages listed in Setup.

**Microphone permission or frontend error**  
Use `http://127.0.0.1:5500`, grant microphone access, and keep the API running on port 8000. `file://` or a different frontend origin is not supported by the API CORS configuration.

**Audio prediction returns HTTP 400**  
The file must be WAV format, non-empty, and no longer than 15 seconds.

**Audio prediction returns HTTP 413**  
The uploaded file exceeds 20 MB.

## Production integration checklist

Before integrating with another system:

1. Obtain legal and privacy approval for recording, storage, and processing.
2. Define an explicit human-review owner and escalation workflow.
3. Add authentication, authorization, TLS, rate limiting, and audit logging.
4. Pin and version model artifacts and application releases.
5. Validate with controlled, independently annotated recordings.
6. Measure false alarms and missed events across languages, accents, noise,
   microphones, and contexts.
7. Add monitoring for model failures, latency, and unexpected output ranges.
8. Define retention, deletion, access, appeal, and incident-response policies.
9. Require a documented sign-off before enabling any notification workflow.
10. Keep the system disabled by default until the above controls are complete.
