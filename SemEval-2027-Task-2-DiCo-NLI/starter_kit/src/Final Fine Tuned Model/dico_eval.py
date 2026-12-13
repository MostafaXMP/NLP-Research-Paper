"""DiCo-NLI data loading and official-style scoring (no torch needed).

Metrics (ported from the starter-kit baseline, tfidf_logreg.py):
  * weighted F1 over the 4 labels
  * SoftCons: over reversible gold pairs (EQUIVALENCE / FORWARD / BACKWARD),
    fraction where pred(x) and pred(x_rev) are label-reversals of each other
  * HardCons: fraction where BOTH predictions equal their gold labels
The reference file (reverse_pair_id) is used only AFTER prediction, for scoring.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
# class i of a pair  <->  class REV_IDX[i] of the swapped pair
REV_IDX = [LABEL2ID["EQUIVALENCE"], LABEL2ID["BACKWARD_ENTAILMENT"],
           LABEL2ID["FORWARD_ENTAILMENT"], LABEL2ID["NEGATIVE_OTHER"]]
REVERSAL = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}


def load_labeled(path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    need = {"instance_id", "pair_id", "text1", "text2", "label"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = df.copy()
    for c in ("instance_id", "pair_id", "label"):
        df[c] = df[c].astype("string").str.strip()
    if df["instance_id"].isna().any() or df["instance_id"].duplicated().any():
        raise ValueError(f"{path.name}: missing/duplicate instance_id")
    df["text1"] = df["text1"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["text2"] = df["text2"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    bad = sorted(set(df["label"].dropna()) - set(LABELS))
    if bad or df["label"].isna().any():
        raise ValueError(f"{path.name}: unexpected/missing labels {bad}")
    df["instance_id"] = df["instance_id"].astype(str)
    df["pair_id"] = df["pair_id"].astype(str)
    df["label"] = df["label"].astype(str)
    return df.reset_index(drop=True)


def load_unlabeled(path) -> pd.DataFrame:
    """Test-style file: instance_id, text1, text2 (label / pair_id optional and ignored)."""
    path = Path(path)
    df = pd.read_csv(path)
    need = {"instance_id", "text1", "text2"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = df.copy()
    df["instance_id"] = df["instance_id"].astype(str).str.strip()
    if df["instance_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate instance_id")
    for c in ("text1", "text2"):
        df[c] = df[c].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df[["instance_id", "text1", "text2"]].reset_index(drop=True)


def load_reference(path) -> pd.DataFrame:
    ref = pd.read_csv(path)
    need = {"instance_id", "reverse_pair_id", "label"}
    missing = need - set(ref.columns)
    if missing:
        raise ValueError(f"{Path(path).name} is missing columns: {sorted(missing)}")
    ref = ref[["instance_id", "reverse_pair_id", "label"]].copy()
    for c in ref.columns:
        ref[c] = ref[c].astype("string").str.strip()
    ref["instance_id"] = ref["instance_id"].astype(str)
    return ref


def align_reference(eval_df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    if set(eval_df["instance_id"]) != set(ref["instance_id"]):
        raise ValueError("participant_labeled and reference have different instance_id sets")
    m = ref.merge(eval_df[["instance_id", "label"]], on="instance_id",
                  suffixes=("_reference", "_participant"), validate="one_to_one")
    if (m["label_reference"] != m["label_participant"]).any():
        raise ValueError("Gold labels differ between participant_labeled and reference")
    return m[["instance_id", "reverse_pair_id", "label_reference"]].rename(
        columns={"label_reference": "label"})


def calculate_consistency(predictions: pd.DataFrame, reference: pd.DataFrame) -> dict:
    pred = predictions.set_index("instance_id")["prediction"].to_dict()
    gold = reference.set_index("instance_id")["label"].to_dict()
    rev = reference.set_index("instance_id")["reverse_pair_id"].to_dict()
    seen, soft, hard, n_rev, n_missing, n_bad = set(), 0, 0, 0, 0, 0
    for iid, rid in rev.items():
        if pd.isna(rid) or str(rid).strip() in {"", "<NA>"}:
            n_missing += 1
            continue
        rid = str(rid)
        if rid not in pred or iid not in pred:
            n_missing += 1
            continue
        key = tuple(sorted((str(iid), rid)))
        if key in seen:
            continue
        seen.add(key)
        ga, gb = str(gold[iid]), str(gold[rid])
        if ga not in REVERSAL or gb not in REVERSAL:
            continue                      # NEGATIVE_OTHER is excluded
        if REVERSAL[ga] != gb:
            n_bad += 1
            continue
        pa, pb = str(pred[iid]), str(pred[rid])
        n_rev += 1
        if pa in REVERSAL and REVERSAL[pa] == pb:
            soft += 1
        if pa == ga and pb == gb:
            hard += 1
    return {
        "soft_cons": soft / n_rev if n_rev else None,
        "hard_cons": hard / n_rev if n_rev else None,
        "reversible_pairs": n_rev,
        "soft_consistent_pairs": soft,
        "hard_consistent_pairs": hard,
        "missing_reverse_references": n_missing,
        "invalid_gold_reversal_pairs": n_bad,
    }


def score(df: pd.DataFrame, probs: np.ndarray, reference: pd.DataFrame):
    """probs: (n, 4) in LABELS order, rows aligned with df. Returns (metrics, preds)."""
    preds = [LABELS[i] for i in np.asarray(probs).argmax(1)]
    y = df["label"].tolist()
    frame = pd.DataFrame({"instance_id": df["instance_id"].tolist(), "prediction": preds})
    m = {
        "accuracy": float(accuracy_score(y, preds)),
        "weighted_f1": float(f1_score(y, preds, average="weighted", labels=LABELS, zero_division=0)),
        "macro_f1": float(f1_score(y, preds, average="macro", labels=LABELS, zero_division=0)),
    }
    c = calculate_consistency(frame, reference)
    m["soft_cons"], m["hard_cons"], m["reversible_pairs"] = c["soft_cons"], c["hard_cons"], c["reversible_pairs"]
    return m, preds


def fmt(m: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.4f}"
    return (f"wF1 {m['weighted_f1']:.4f} | SoftCons {f(m['soft_cons'])} | "
            f"HardCons {f(m['hard_cons'])} | acc {m['accuracy']:.4f} | macroF1 {m['macro_f1']:.4f}")
