# Model card: Safe-AI Voice

## Model summary

Safe-AI Voice uses `microsoft/wavlm-base` to produce a mean-pooled audio
embedding and a supervised classifier to predict one of eight acted emotions:
neutral, calm, happy, sad, angry, fearful, disgust, and surprised.

The emotion probabilities are then passed through a fixed, documented
heuristic that produces a 0-100 stress approximation. This approximation is
not a stress model and has no clinical validation.

A separate threat-risk heuristic converts the same probabilities into a
human-reviewed indicator. It is not a threat detector, intent classifier, or
proof of danger.

## Intended use

Approved uses:

- Research demonstrations of speech emotion classification.
- Evaluation of model behavior on controlled recordings.
- Educational discussion of model uncertainty and responsible AI.
- Development of a future stress model with appropriate labeled data.
- Research into a human-reviewed threat-risk indicator using observable,
  independently annotated incident labels.

Not approved uses:

- Diagnosis, screening, triage, or treatment decisions.
- Emergency detection or crisis intervention.
- Automatic exclusion, accusation, enforcement, or emergency escalation.
- Employment, insurance, credit, education, or access decisions.
- Monitoring employees, students, patients, or other people without informed
  consent.
- Inferring a person's emotional state from a single recording as a fact.

## Training data

The emotion classifier is trained on RAVDESS, a validated corpus of professional
actors performing emotional speech. RAVDESS is useful for controlled emotion
recognition experiments but does not contain clinical stress labels or
spontaneous emotional speech.

Important implications:

- The data contains acted rather than naturally occurring expressions.
- The dataset may not represent all ages, accents, cultures, languages,
  disabilities, speaking styles, or recording environments.
- Performance may degrade substantially for live or noisy microphone audio.
- The dataset does not establish a causal relationship between a predicted
  emotion and stress.
- The dataset does not contain real meeting audio or threat incidents.

## Evaluation

The checked-in results use a speaker-independent split:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| WavLM + logistic regression | 52.22% | 0.53 |
| MFCC + Random Forest | 41.39% | 0.41 |

The reports show substantial class-specific differences. For example, the
WavLM model has lower recall for angry, neutral, and happy recordings, while
the Random Forest model has low recall for disgusted and surprised recordings.
Accuracy alone does not adequately describe these failures.

The evaluation is a dataset benchmark, not evidence of real-world or clinical
performance. It should be repeated on independent, representative recordings
before any operational use.

## Stress approximation

The current stress score is a weighted average of the eight emotion
probabilities. The weights and score bands are manually selected heuristics,
not fitted to stress outcomes. They must not be interpreted as calibrated
probabilities.

The `src/calibrate_stress.py` script provides a candidate calibration workflow
for datasets containing:

- participant identifiers;
- emotion probabilities for all eight emotions;
- a validated continuous stress target from 0 to 100.

The script uses a participant-independent split and reports holdout MAE and
R-squared. It outputs candidate weights only; it does not replace the current
weights automatically.

A clinical or operational deployment requires external validation, prospective
testing, uncertainty calibration, subgroup analysis, and review by qualified
clinical and ethics professionals.

## Threat-risk indicator

The threat-risk indicator uses a separate set of heuristic weights. It assigns
the largest values to angry and fearful speech, lower values to negative
low-arousal emotions, and small values to calm and happy speech. The score
does not incorporate context, language, identity, prior incidents, or
observable behavior outside the recording.

The indicator reports model confidence and normalized probability uncertainty.
It does not automatically notify anyone or trigger emergency action. Any
operational tier requires a human review protocol and independently validated
incident labels.

Suitable evaluation labels describe observable events, such as an annotated
disruption or confirmed incident. They must not be inferred from a person's
unreported internal stress.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Emotion labels are mistaken for truth | Display confidence and a non-diagnostic disclaimer |
| Stress output is mistaken for diagnosis | Keep the stress score explicitly heuristic and prohibit clinical use |
| Threat output is mistaken for proof of danger | Require human review and prohibit automatic enforcement |
| Poor microphone or cultural generalization | Document the RAVDESS limitations and evaluate on representative data |
| Class imbalance or model error | Use speaker-independent splits and report per-class metrics |
| Sensitive voice recordings are exposed | Process locally, avoid retention by default, obtain consent |
| Users rely on an unsupported alert | Do not provide crisis or emergency recommendations |
| Model behavior changes unnoticed | Version artifacts, report data/model versions, run regression tests |

## Failure modes

- Empty, truncated, noisy, or unsupported audio.
- Speech in an accent or language not represented by the training data.
- Multiple speakers or overlapping voices.
- An emotionally neutral recording from a person who is actually stressed.
- A strongly negative expression that is acting, sarcasm, or contextual
  performance rather than the person's internal state.
- Overconfident probabilities produced by a model that is poorly calibrated.

## Ethical and governance requirements

Before expanding the project:

1. Obtain informed consent and explain purpose, retention, and deletion.
2. Establish an independent, representative evaluation dataset.
3. Validate stress targets against recognized instruments or physiological
   measurements with appropriate clinical oversight.
4. Evaluate subgroup performance and false-positive/false-negative impacts.
5. Define human review, appeal, and stop-use procedures.
6. Conduct privacy, security, and accessibility reviews.
7. Publish model, data, and evaluation versions with every release.
8. Validate threat-risk labels with independent annotators and incident
   evidence before any operational use.
