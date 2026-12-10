"""TF-IDF + Logistic Regression baseline for DiCo-NLI.

Two supported modes
-------------------
1) Dev-only prototype (when only the two Dev files are available):
   Run grouped cross-validation on participant_labeled.csv. All instances
   sharing a pair_id stay in the same fold, so the original/reversed rows
   cannot leak across folds.

2) Proper train/dev experiment (recommended):
   Train on the official Train participant_labeled.csv and evaluate on the
   Dev participant_labeled.csv. The Dev reference.csv is used only AFTER
   prediction to calculate reversal-consistency metrics; it is never a model
   input or feature.

The model predicts each ordered text pair independently. It does not use
instance_id, pair_id, reverse_pair_id, row order, or any paired prediction
when producing a label.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

LABELS = [
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]

REVERSAL = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}

REQUIRED_LABELED_COLUMNS = {
    "instance_id",
    "pair_id",
    "text1",
    "text2",
    "label",
}
REQUIRED_REFERENCE_COLUMNS = {"instance_id", "reverse_pair_id", "label"}

#==================================================== your path
DEFAULT_DATA_CSV = Path(
    r"Your Path Here"
)
#===================================================== 

def load_labeled_csv(path: Path) -> pd.DataFrame:
    """Load and validate a participant_labeled CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Could not find labeled CSV: {path}")

    # The official files are UTF-8 CSV files. keep_default_na handles empty cells.
    df = pd.read_csv(path)
    missing = REQUIRED_LABELED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    df = df.copy()
    for column in ("instance_id", "pair_id", "label"):
        df[column] = df[column].astype("string").str.strip()

    if df["instance_id"].isna().any() or df["instance_id"].duplicated().any():
        raise ValueError(f"{path.name} has missing or duplicate instance_id values")
    if df["pair_id"].isna().any():
        raise ValueError(f"{path.name} has missing pair_id values")

    df["text1"] = df["text1"].fillna("").astype(str)
    df["text2"] = df["text2"].fillna("").astype(str)

    unknown_labels = sorted(set(df["label"].dropna()) - set(LABELS))
    if unknown_labels or df["label"].isna().any():
        raise ValueError(
            f"Unexpected/missing labels in {path.name}: {unknown_labels}"
        )

    # Explicit role markers preserve the order and semantic role of each phrase.
    # IMPORTANT: only text1 and text2 enter model_input; IDs are not features.
    df["model_input"] = (
        "[PREMISE] " + df["text1"].str.strip()
        + " [HYPOTHESIS] " + df["text2"].str.strip()
    )
    return df


def load_reference_csv(path: Path) -> pd.DataFrame:
    """Load the reference file used only for post-prediction scoring."""
    if not path.is_file():
        raise FileNotFoundError(f"Could not find reference CSV: {path}")

    ref = pd.read_csv(path)
    missing = REQUIRED_REFERENCE_COLUMNS - set(ref.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    ref = ref[["instance_id", "reverse_pair_id", "label"]].copy()
    ref["instance_id"] = ref["instance_id"].astype("string").str.strip()
    ref["reverse_pair_id"] = ref["reverse_pair_id"].astype("string").str.strip()
    ref["label"] = ref["label"].astype("string").str.strip()

    if ref["instance_id"].isna().any() or ref["instance_id"].duplicated().any():
        raise ValueError(f"{path.name} has missing or duplicate instance_id values")
    return ref


def build_model(class_weight: str) -> Pipeline:
    """Create a word + character TF-IDF feature extractor and classifier."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                    max_features=200_000,
                ),
            ),
        ]
    )

    weight = None if class_weight == "none" else "balanced"
    classifier = LogisticRegression(
        C=2.0,
        max_iter=3000,
        class_weight=weight,
        solver="lbfgs",
        random_state=42,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def validate_reference_alignment(
    evaluation_df: pd.DataFrame, reference_df: pd.DataFrame
) -> pd.DataFrame:
    """Ensure the reference corresponds exactly to the evaluated instances."""
    eval_ids = set(evaluation_df["instance_id"].astype(str))
    ref_ids = set(reference_df["instance_id"].astype(str))
    if eval_ids != ref_ids:
        missing_in_ref = sorted(eval_ids - ref_ids)[:5]
        extra_in_ref = sorted(ref_ids - eval_ids)[:5]
        raise ValueError(
            "The participant_labeled and reference files do not contain the "
            "same instance_id set. "
            f"Missing in reference (first 5): {missing_in_ref}; "
            f"extra in reference (first 5): {extra_in_ref}"
        )

    merged = reference_df.merge(
        evaluation_df[["instance_id", "label"]],
        on="instance_id",
        how="left",
        suffixes=("_reference", "_participant"),
        validate="one_to_one",
    )
    mismatch = merged[merged["label_reference"] != merged["label_participant"]]
    if not mismatch.empty:
        examples = mismatch[["instance_id", "label_reference", "label_participant"]]
        raise ValueError(
            "Gold labels differ between participant_labeled.csv and "
            f"reference.csv. Examples:\n{examples.head().to_string(index=False)}"
        )

    return merged[["instance_id", "reverse_pair_id", "label_reference"]].rename(
        columns={"label_reference": "label"}
    )


def calculate_consistency(
    predictions: pd.DataFrame, reference: pd.DataFrame
) -> dict[str, Any]:
    """Calculate SoftCons and HardCons over reversible source pairs.

    This function runs only after predictions have been generated. The reverse
    mapping is evaluation metadata, not an input to the classifier.
    """
    pred_by_id = predictions.set_index("instance_id")["prediction"].to_dict()
    gold_by_id = reference.set_index("instance_id")["label"].to_dict()
    reverse_by_id = reference.set_index("instance_id")["reverse_pair_id"].to_dict()

    seen_pairs: set[tuple[str, str]] = set()
    soft_correct = 0
    hard_correct = 0
    reversible_pair_count = 0
    missing_reverse_count = 0
    invalid_gold_pair_count = 0

    for instance_id, reverse_id_value in reverse_by_id.items():
        if pd.isna(reverse_id_value) or str(reverse_id_value).strip() in {"", "<NA>"}:
            missing_reverse_count += 1
            continue

        reverse_id = str(reverse_id_value)
        if reverse_id not in pred_by_id or instance_id not in pred_by_id:
            missing_reverse_count += 1
            continue

        # Count each unordered pair once, even though reference lists both rows.
        pair_key = tuple(sorted((str(instance_id), reverse_id)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        gold_a = str(gold_by_id[instance_id])
        gold_b = str(gold_by_id[reverse_id])
        if gold_a not in REVERSAL or gold_b not in REVERSAL:
            # NEGATIVE_OTHER is deliberately excluded from consistency metrics.
            continue
        if REVERSAL[gold_a] != gold_b:
            invalid_gold_pair_count += 1
            continue

        pred_a = str(pred_by_id[instance_id])
        pred_b = str(pred_by_id[reverse_id])
        reversible_pair_count += 1

        if pred_a in REVERSAL and REVERSAL[pred_a] == pred_b:
            soft_correct += 1
        if pred_a == gold_a and pred_b == gold_b:
            hard_correct += 1

    if reversible_pair_count == 0:
        soft_cons = None
        hard_cons = None
    else:
        soft_cons = soft_correct / reversible_pair_count
        hard_cons = hard_correct / reversible_pair_count

    return {
        "soft_cons": soft_cons,
        "hard_cons": hard_cons,
        "reversible_pairs": reversible_pair_count,
        "soft_consistent_pairs": soft_correct,
        "hard_consistent_pairs": hard_correct,
        "missing_reverse_references": missing_reverse_count,
        "invalid_gold_reversal_pairs": invalid_gold_pair_count,
    }


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: list[str],
    prediction_frame: pd.DataFrame,
    reference: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    """Write standard classification and DiCo-NLI consistency diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", labels=LABELS, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)
        ),
    }
    metrics.update(calculate_consistency(prediction_frame, reference))

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
        digits=4,
    )
    (output_dir / f"{prefix}_classification_report.txt").write_text(
        report, encoding="utf-8"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        output_dir / f"{prefix}_confusion_matrix.csv", index_label="gold_label"
    )

    with (output_dir / f"{prefix}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    prediction_frame.to_csv(
        output_dir / f"{prefix}_predictions.csv", index=False
    )

    print(f"\n=== {prefix} results ===")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Macro F1:    {metrics['macro_f1']:.4f}")
    if metrics["soft_cons"] is not None:
        print(f"SoftCons:    {metrics['soft_cons']:.4f}")
        print(f"HardCons:    {metrics['hard_cons']:.4f}")
        print(f"Reversible pairs scored: {metrics['reversible_pairs']}")
    else:
        print("SoftCons/HardCons: unavailable (no valid reversible pairs found)")
    print(f"\n{report}")
    return metrics


def run_grouped_cv(
    evaluation_df: pd.DataFrame,
    reference: pd.DataFrame,
    output_dir: Path,
    n_splits: int,
    class_weight: str,
) -> None:
    """Generate out-of-fold predictions, keeping each pair_id in one fold."""
    if n_splits < 2:
        raise ValueError("--cv-folds must be at least 2")
    if evaluation_df["pair_id"].nunique() < n_splits:
        raise ValueError(
            f"Need at least {n_splits} unique pair_id values for grouped CV; "
            f"found {evaluation_df['pair_id'].nunique()}"
        )

    X = evaluation_df["model_input"]
    y = evaluation_df["label"].astype(str)
    groups = evaluation_df["pair_id"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=42
    )

    oof_predictions: list[str | None] = [None] * len(evaluation_df)
    for fold_number, (train_indices, valid_indices) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        model = build_model(class_weight)
        model.fit(X.iloc[train_indices], y.iloc[train_indices])
        fold_predictions = model.predict(X.iloc[valid_indices]).tolist()
        for row_index, prediction in zip(valid_indices, fold_predictions):
            oof_predictions[int(row_index)] = str(prediction)

        fold_f1 = f1_score(
            y.iloc[valid_indices],
            fold_predictions,
            average="weighted",
            labels=LABELS,
            zero_division=0,
        )
        print(f"Fold {fold_number}/{n_splits} weighted F1: {fold_f1:.4f}")

    if any(value is None for value in oof_predictions):
        raise RuntimeError("Some rows did not receive an out-of-fold prediction")

    prediction_frame = pd.DataFrame(
        {
            "instance_id": evaluation_df["instance_id"].astype(str).tolist(),
            "prediction": [str(value) for value in oof_predictions],
        }
    )
    aligned_reference = validate_reference_alignment(evaluation_df, reference)
    evaluate_predictions(
        y_true=y,
        y_pred=[str(value) for value in oof_predictions],
        prediction_frame=prediction_frame,
        reference=aligned_reference,
        output_dir=output_dir,
        prefix="dev_grouped_cv",
    )


def run_train_dev(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    reference: pd.DataFrame,
    output_dir: Path,
    class_weight: str,
) -> None:
    """Train on the official Train split and evaluate on the Dev split."""
    overlap = set(train_df["pair_id"].astype(str)) & set(
        evaluation_df["pair_id"].astype(str)
    )
    if overlap:
        raise ValueError(
            "Train and Dev contain overlapping pair_id values. Do not evaluate "
            "with source pairs shared across splits. Example IDs: "
            f"{sorted(overlap)[:5]}"
        )

    model = build_model(class_weight)
    model.fit(train_df["model_input"], train_df["label"].astype(str))
    predictions = model.predict(evaluation_df["model_input"]).tolist()

    prediction_frame = pd.DataFrame(
        {
            "instance_id": evaluation_df["instance_id"].astype(str).tolist(),
            "prediction": [str(value) for value in predictions],
        }
    )
    aligned_reference = validate_reference_alignment(evaluation_df, reference)
    evaluate_predictions(
        y_true=evaluation_df["label"].astype(str),
        y_pred=[str(value) for value in predictions],
        prediction_frame=prediction_frame,
        reference=aligned_reference,
        output_dir=output_dir,
        prefix="dev",
    )
    joblib.dump(model, output_dir / "tfidf_logreg_model.joblib")
    print(f"Saved trained model to: parse_args{output_dir / 'tfidf_logreg_model.joblib'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DiCo-NLI TF-IDF + Logistic Regression baseline"
    )

    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help="Labeled CSV for evaluation or grouped cross-validation",
    )

    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=None,
        help="Reference CSV. If omitted, eval-csv is also used as reference.",
    )

    parser.add_argument(
        "--train-csv",
        type=Path,
        default=None,
        help="Optional Train CSV. If provided, trains on it and evaluates on eval-csv.",
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of grouped CV folds (default: 5)",
    )

    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
        help="Use balanced class weights or no class weighting",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tfidf_logreg"),
        help="Where metrics, predictions and model are saved",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        evaluation_df = load_labeled_csv(args.eval_csv)

        reference_path = args.reference_csv or args.eval_csv
        reference = load_reference_csv(reference_path)

        print("\n" + "=" * 60)
        print("DiCo-NLI TF-IDF + Logistic Regression")
        print("=" * 60)

        print(f"\nDataset: {args.eval_csv}")
        print(f"Reference: {reference_path}")
        print(f"Evaluation rows: {len(evaluation_df)}")
        print(f"Unique source pairs: {evaluation_df['pair_id'].nunique()}")

        print(
            "\nIDs and reverse links are evaluation metadata, "
            "not model features."
        )

        if args.train_csv is None:

            print("\nMODE: Grouped Cross-Validation")

            run_grouped_cv(
                evaluation_df=evaluation_df,
                reference=reference,
                output_dir=args.output_dir,
                n_splits=args.cv_folds,
                class_weight=args.class_weight,
            )

        else:
            train_df = load_labeled_csv(args.train_csv)

            print(f"\nTraining rows: {len(train_df)}")
            print("\nMODE: Train on Train / Evaluate on Dev")

            run_train_dev(
                train_df=train_df,
                evaluation_df=evaluation_df,
                reference=reference,
                output_dir=args.output_dir,
                class_weight=args.class_weight,
            )

        return 0

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())



