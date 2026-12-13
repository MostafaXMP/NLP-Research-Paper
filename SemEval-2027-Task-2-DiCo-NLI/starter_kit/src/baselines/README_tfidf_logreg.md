# TF-IDF + Logistic Regression Baseline for DiCo-NLI

`tfidf_logreg.py` is the starter-kit baseline for DiCo-NLI (SemEval-2027 Task 2, Track 1). It also defines the reference implementation of the metrics (SoftCons, HardCons) that the DeBERTa notebook ports.

## How it works
- Each ordered pair is turned into one string: `[PREMISE] <text1> [HYPOTHESIS] <text2>`.
- Features: word TF-IDF (1-2 grams) plus character TF-IDF (`char_wb`, 2-5 grams, max 200k features).
- Classifier: Logistic Regression (`C=2.0`, `lbfgs`, balanced class weights by default).
- Each pair is predicted independently. `instance_id`, `pair_id`, `reverse_pair_id` and row order are **not** features.

## Modes
1. **Train/Dev (recommended)**: train on the official Train file, evaluate on Dev. The script aborts if Train and Dev share `pair_id` values.
2. **Dev-only prototype**: if `--train-csv` is omitted, runs grouped stratified K-fold CV on the Dev file, keeping all rows of a `pair_id` in the same fold. Scores are prototype estimates, not official Dev scores.

The reference CSV is used only after prediction, to compute consistency metrics.

## Usage
```bash
# Train on Train, evaluate on Dev
python tfidf_logreg.py \
  --train-csv dico_nli_train_track1_participant_labeled.csv \
  --eval-csv  dico_nli_dev_track1_participant_labeled.csv \
  --reference-csv dico_nli_dev_track1_reference.csv \
  --output-dir results/tfidf_logreg

# Dev-only grouped CV
python tfidf_logreg.py --eval-csv <dev_labeled.csv> --reference-csv <dev_reference.csv> --cv-folds 5
```
Options: `--class-weight {balanced,none}`, `--cv-folds N`, `--output-dir PATH`.

## Requirements
Python 3, `pandas`, `scikit-learn`, `joblib`.

## Metrics
- Accuracy, weighted F1, macro F1.
- **SoftCons**: over reversible gold pairs (EQUIVALENCE / FORWARD / BACKWARD), fraction where the predictions for x and its reverse are label-reversals of each other.
- **HardCons**: fraction where both predictions equal their gold labels.
- `NEGATIVE_OTHER` pairs are excluded from the consistency metrics.

## Outputs (in `--output-dir`)
`dev_metrics.json`, `dev_classification_report.txt`, `dev_confusion_matrix.csv`, `dev_predictions.csv`, and `tfidf_logreg_model.joblib` (Train/Dev mode). In CV mode the prefix is `dev_grouped_cv` and no model is saved.
