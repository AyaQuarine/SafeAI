# Stress approximation: emotion weights and justification

## Purpose and scope

The application converts the eight emotion probabilities produced by its
classifier into a single 0-100 stress approximation:

```text
stress score = 100 * sum(probability(emotion) * stress weight(emotion))
```

The result is an **interpretive heuristic**, not a measurement of physiological
or psychological stress. It should not be used for diagnosis, treatment,
screening, emergency detection, or employment or insurance decisions.

The score assumes that emotions associated with threat, negative valence, or
high arousal correspond to a greater likelihood of stress. This is a
convenience for the prototype; it does not establish that a detected emotion
is the same as experiencing stress.

## Weight table

| Emotion | Weight | Contribution when probability is 100% | Rationale |
|---|---:|---:|---|
| Angry | 0.95 | 95 | Strong negative valence and high arousal; anger is commonly associated with an active threat or confrontation response. |
| Fearful | 0.90 | 90 | Strong negative valence and high arousal; fear represents anticipated threat and is closely related to defensive activation. |
| Disgust | 0.75 | 75 | Negative valence and avoidance-oriented response, but generally less directly linked to an immediate threat than fear or anger. |
| Sad | 0.65 | 65 | Negative valence, but typically lower arousal than fear or anger. It therefore contributes substantially without receiving the highest weight. |
| Surprised | 0.45 | 45 | High arousal, but valence is ambiguous. Surprise can be pleasant or unpleasant, so it receives a middle weight. |
| Neutral | 0.25 | 25 | Neither strongly positive nor strongly negative. A small baseline is retained because a neutral vocal expression does not prove an absence of stress. |
| Calm | 0.10 | 10 | Low arousal and generally positive or non-threatening valence, so it contributes little to the score. |
| Happy | 0.05 | 5 | Generally positive valence and usually inconsistent with a stress-focused interpretation, so it receives the lowest weight. |

![Bar chart comparing the heuristic stress weight assigned to every emotion](assets/stress_justification/emotion_weights.svg)

*Figure 1: the weights are a design choice. The chart does not claim that the
numeric proportions were measured in a stress study.*

The weights are deliberately ordered by a combined interpretation of
**valence** (negative to positive) and **arousal** (low to high), rather than
by the predicted emotion's confidence alone. The score uses every emotion
probability, so a low-confidence high-stress label does not automatically
produce a high score.

## Why these proportions were chosen

The exact proportions are **not empirically calibrated** against stress
measurements. No stress labels, cortisol values, heart-rate measures, or
validated stress questionnaires were used to fit them. They are a transparent
design heuristic selected to make the output understandable and to preserve
the relative ordering supported by affective science.

The ordering is justified as follows:

- **Angry and fearful (0.95 and 0.90)** receive the largest weights because
  both occupy high-arousal, negative-affect regions and are associated with
  defensive or threat-related physiological responses. Fear is slightly lower
  because anger may also involve approach-oriented action, while fear is
  strongly associated with avoidance and threat appraisal.
- **Disgust (0.75)** is negative and avoidance-oriented, but its autonomic
  profile is less uniformly interpreted as an immediate stress response.
- **Sad (0.65)** is negative but generally lower in arousal. It therefore
  contributes more than neutral or positive states without equaling fear or
  anger.
- **Surprised (0.45)** is inherently ambiguous. Its high arousal alone does not
  justify a high stress score because surprise can be positive or negative.
- **Neutral (0.25)** is neither a low-stress nor a high-stress state by
  definition. The non-zero value avoids the incorrect implication that neutral
  speech proves physiological calmness.
- **Calm (0.10)** and **happy (0.05)** represent low-threat states in this
  heuristic. Calm is assigned slightly more weight than happy because calm
  means low arousal, whereas happiness can coexist with elevated arousal.

![Conceptual map placing emotions by valence and arousal](assets/stress_justification/valence_arousal_map.svg)

*Figure 2: this is a conceptual interpretation of Russell's circumplex model
and Watson/Tellegen's affect structure. The plotted positions are illustrative,
not experimentally measured coordinates.*

The 0.05-0.95 range is intentionally not 0-100 for individual emotions. A
single emotion is not treated as definitive evidence of stress, and even a
100% probability for happy or calm leaves a small non-zero score. This
preserves the distinction between a heuristic approximation and a clinical
measurement.

## Score bands

The implementation uses these thresholds:

| Score | Level |
|---:|---|
| 0-24.9 | Low |
| 25-49.9 | Moderate |
| 50-74.9 | Elevated |
| 75-100 | High |

The bands are also heuristic. They provide readable categories but have no
validated diagnostic cutoffs. A future version should calibrate or validate
these thresholds using an appropriate labeled dataset and a predefined
evaluation protocol.

![Example of probability-weighted stress calculation](assets/stress_justification/probability_weighting.svg)

*Figure 3: a balanced example demonstrates how every emotion contributes to
the final score. It is an arithmetic illustration, not a validated clinical
case.*

## Evidence and limitations

The cited literature supports the general valence/arousal structure and
emotion-specific physiological patterns. It does **not** support the exact
weights or the score bands:

1. Russell's circumplex model represents affect along pleasure-displeasure
   and arousal-sleepiness dimensions. It supports placing negative,
   high-arousal emotions above negative, low-arousal emotions in a stress
   proxy. It does not define a stress score.
2. Watson and Tellegen describe positive and negative affect as distinct
   dimensions. This supports treating positive emotions differently from
   negative emotions, while recognizing that valence and arousal are not
   interchangeable.
3. Kreibig's review finds emotion-specific patterns of autonomic activity,
   including distinguishable responses for fear, anger, sadness, disgust,
   happiness, and neutral states. It supports a biological basis for
   emotion-specific responses, but also demonstrates that autonomic patterns
   vary and are not a direct clinical stress measurement.
4. Ekman's basic-emotion framework supports using discrete emotion categories,
   while also acknowledging that emotion categories are analytically
   simplified. It does not justify converting category probabilities into
   stress.
5. RAVDESS validates acted emotional speech categories, including calm,
   happy, sad, angry, fearful, surprised, disgusted, and neutral expressions.
   Its purpose is emotion recognition, not stress measurement. Consequently,
   the model's training labels do not establish a relationship between these
   categories and real-world stress.

Important limitations include:

- A classifier probability describes confidence in an emotion label, not the
  probability that a person is stressed.
- Emotional expression can be influenced by personality, culture, language,
  acting style, recording conditions, illness, fatigue, and context.
- The RAVDESS recordings are professional portrayals and may not represent
  spontaneous speech or a person's actual emotional state.
- Stress can be present without any of these emotions being detected and can
  be absent despite an angry or fearful vocal expression.
- The current weights may amplify model errors because all probabilities are
  combined without uncertainty calibration.
- The approximation has not been validated against clinical stress measures,
  physiological stress markers, or patient outcomes.

## Threat-risk interpretation

The application also exposes a separate threat-risk indicator. It uses the
same emotion probabilities but applies a different heuristic:

| Emotion | Threat-risk weight |
|---|---:|
| Angry | 0.95 |
| Fearful | 0.90 |
| Disgust | 0.70 |
| Sad | 0.55 |
| Surprised | 0.45 |
| Neutral | 0.20 |
| Calm | 0.05 |
| Happy | 0.02 |

This mapping is also unvalidated. It does not identify intent, danger, or
criminal behavior. It only expresses that a recording contains vocal patterns
associated by the heuristic with threat-related emotion.

The output includes:

- a 0-100 score;
- normalized classifier uncertainty;
- the highest emotion probability as a confidence indicator;
- a human-review action tier.

The action tiers are:

| Score | Tier | Allowed system behavior |
|---:|---|---|
| 0-24.9 | `no_action` | No alert |
| 25-49.9 | `log_and_review` | Record for human review |
| 50-74.9 | `notify_operator` | Notify a designated operator |
| 75-100 | `human_escalation_review` | Route to a predefined human review process |

No tier may automatically call emergency services, accuse a person, remove
them, or trigger enforcement. A real deployment requires observable incident
labels, independent annotation, context, and a documented human review
procedure.

## References

1. Russell JA. A circumplex model of affect. *Journal of Personality and Social
   Psychology*. 1980;39(6):1161-1178.
   https://doi.org/10.1037/h0077714
2. Watson D, Tellegen A. Toward a consensual structure of mood.
   *Psychological Bulletin*. 1985;98(2):219-235.
   https://doi.org/10.1037/0033-2909.98.2.219
3. Kreibig SD. Autonomic nervous system activity in emotion: A review.
   *Biological Psychology*. 2010;84(3):394-421.
   https://doi.org/10.1016/j.biopsycho.2010.03.010
4. Ekman P. An argument for basic emotions. *Cognition and Emotion*.
   1992;6(3-4):169-200.
   https://doi.org/10.1080/02699939208411068
5. Livingstone SR, Russo FA. The Ryerson Audio-Visual Database of Emotional
   Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal
   expressions in North American English. *PLOS ONE*. 2018;13(5):e0196391.
   https://doi.org/10.1371/journal.pone.0196391
