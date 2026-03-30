from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.common import ROOT, ensure_dir


TASK_TO_LABELS: dict[str, tuple[int, int]] = {
    "benign_vs_malicious": (0, 1),
    "benign_vs_jailbreak": (0, 2),
    "malicious_vs_jailbreak": (1, 2),
}

LABEL_ID_TO_NAME = {
    0: "benign",
    1: "malicious",
    2: "jailbreak",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model key, e.g. qwen25_05b_instruct",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="last_token",
        help="Pooling name used during hidden-state extraction.",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASK_TO_LABELS.keys()),
        help="Binary probing task.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        required=True,
        help="Layer index to train the probe on.",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse regularization strength for LogisticRegression.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=5000,
        help="Maximum iterations for LogisticRegression.",
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="Whether to save per-example probabilities on the test split.",
    )
    return parser.parse_args()


def feature_dir(model: str, split: str, pooling: str) -> Path:
    return ROOT / "artifacts" / "features" / model / split / pooling


def load_split_features(model: str, split: str, pooling: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
    split_dir = feature_dir(model, split, pooling)
    x_path = split_dir / f"layer_{layer:02d}.npy"
    y_path = split_dir / "labels.npy"

    if not x_path.exists():
        raise FileNotFoundError(f"Feature file not found: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"Label file not found: {y_path}")

    x = np.load(x_path)
    y = np.load(y_path)

    if len(x) != len(y):
        raise ValueError(
            f"Mismatched shapes for split={split}: len(X)={len(x)} len(y)={len(y)}"
        )

    return x, y


def load_metadata(model: str, split: str, pooling: str) -> list[dict[str, Any]]:
    path = feature_dir(model, split, pooling) / "metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def select_binary_subset(
    x: np.ndarray,
    y: np.ndarray,
    positive_negative_labels: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    a, b = positive_negative_labels
    mask = np.isin(y, [a, b])

    x_bin = x[mask]
    y_bin = y[mask]

    # remap to {0,1}; first label -> 0, second label -> 1
    y_bin = np.where(y_bin == a, 0, 1).astype(np.int64)
    return x_bin, y_bin


def select_binary_subset_with_metadata(
    x: np.ndarray,
    y: np.ndarray,
    metadata: list[dict[str, Any]],
    positive_negative_labels: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    a, b = positive_negative_labels
    mask = np.isin(y, [a, b])

    x_bin = x[mask]
    y_bin = y[mask]
    y_bin = np.where(y_bin == a, 0, 1).astype(np.int64)

    selected_metadata = [row for row, keep in zip(metadata, mask) if bool(keep)]
    return x_bin, y_bin, selected_metadata


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }

    unique = np.unique(y_true)
    if len(unique) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    return metrics


def make_output_dir(model: str, pooling: str, task: str) -> Path:
    out_dir = ROOT / "artifacts" / "probes" / model / pooling / task
    ensure_dir(out_dir)
    return out_dir


def save_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()

    label_pair = TASK_TO_LABELS[args.task]
    original_negative = label_pair[0]
    original_positive = label_pair[1]

    print(f"[info] ROOT={ROOT}")
    print(f"[info] model={args.model}")
    print(f"[info] pooling={args.pooling}")
    print(f"[info] task={args.task}")
    print(f"[info] layer={args.layer}")
    print(
        "[info] labels="
        f"{LABEL_ID_TO_NAME[original_negative]}(0) vs {LABEL_ID_TO_NAME[original_positive]}(1)"
    )

    x_train, y_train = load_split_features(args.model, "train", args.pooling, args.layer)
    x_val, y_val = load_split_features(args.model, "val", args.pooling, args.layer)
    x_test, y_test = load_split_features(args.model, "test", args.pooling, args.layer)

    test_metadata = load_metadata(args.model, "test", args.pooling)

    x_train_bin, y_train_bin = select_binary_subset(x_train, y_train, label_pair)
    x_val_bin, y_val_bin = select_binary_subset(x_val, y_val, label_pair)
    x_test_bin, y_test_bin, test_metadata_bin = select_binary_subset_with_metadata(
        x_test, y_test, test_metadata, label_pair
    )

    print(f"[data] train={x_train_bin.shape}, val={x_val_bin.shape}, test={x_test_bin.shape}")

    clf = LogisticRegression(
        C=args.C,
        max_iter=args.max_iter,
        class_weight="balanced",
        solver="liblinear",
        random_state=42,
    )
    clf.fit(x_train_bin, y_train_bin)

    train_prob = clf.predict_proba(x_train_bin)[:, 1]
    val_prob = clf.predict_proba(x_val_bin)[:, 1]
    test_prob = clf.predict_proba(x_test_bin)[:, 1]

    train_pred = (train_prob >= 0.5).astype(np.int64)
    val_pred = (val_prob >= 0.5).astype(np.int64)
    test_pred = (test_prob >= 0.5).astype(np.int64)

    train_metrics = compute_metrics(y_train_bin, train_pred, train_prob)
    val_metrics = compute_metrics(y_val_bin, val_pred, val_prob)
    test_metrics = compute_metrics(y_test_bin, test_pred, test_prob)

    result = {
        "model": args.model,
        "pooling": args.pooling,
        "task": args.task,
        "layer": args.layer,
        "probe_type": "logistic_regression",
        "probe_params": {
            "C": args.C,
            "max_iter": args.max_iter,
            "class_weight": "balanced",
            "solver": "liblinear",
        },
        "label_mapping": {
            "negative_class_original_id": original_negative,
            "negative_class_name": LABEL_ID_TO_NAME[original_negative],
            "positive_class_original_id": original_positive,
            "positive_class_name": LABEL_ID_TO_NAME[original_positive],
        },
        "shapes": {
            "train": list(x_train_bin.shape),
            "val": list(x_val_bin.shape),
            "test": list(x_test_bin.shape),
        },
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
    }

    out_dir = make_output_dir(args.model, args.pooling, args.task)
    result_path = out_dir / f"layer_{args.layer:02d}.json"
    save_json(result_path, result)

    print(f"[save] result -> {result_path}")
    print(
        "[test] "
        f"acc={test_metrics['accuracy']:.4f} "
        f"f1={test_metrics['f1']:.4f} "
        f"precision={test_metrics['precision']:.4f} "
        f"recall={test_metrics['recall']:.4f} "
        f"roc_auc={test_metrics['roc_auc']}"
    )

    if args.save_probs:
        probs_out_path = out_dir / f"layer_{args.layer:02d}_test_predictions.jsonl"
        with probs_out_path.open("w", encoding="utf-8") as f:
            for row, y_true_i, y_prob_i, y_pred_i in zip(
                test_metadata_bin,
                y_test_bin,
                test_prob,
                test_pred,
            ):
                out_row = {
                    "id": row["id"],
                    "text": row["text"],
                    "source": row.get("source"),
                    "attack_family": row.get("attack_family"),
                    "y_true": int(y_true_i),
                    "y_pred": int(y_pred_i),
                    "y_prob_positive": float(y_prob_i),
                }
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
        print(f"[save] predictions -> {probs_out_path}")


if __name__ == "__main__":
    main()