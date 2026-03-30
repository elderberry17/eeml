from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from data.common import ROOT, ensure_dir


TASKS = [
    "benign_vs_malicious",
    "benign_vs_jailbreak",
    "malicious_vs_jailbreak",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="If set, summarize only one model.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="last_token",
        help="Pooling name.",
    )
    return parser.parse_args()


def iter_models(base_dir: Path, only_model: str | None) -> list[str]:
    if only_model is not None:
        return [only_model]

    models = []
    for p in sorted(base_dir.iterdir()):
        if p.is_dir():
            models.append(p.name)
    return models


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_row(result: dict[str, Any]) -> dict[str, Any]:
    test_metrics = result["metrics"]["test"]
    val_metrics = result["metrics"]["val"]
    train_metrics = result["metrics"]["train"]

    row = {
        "model": result["model"],
        "pooling": result["pooling"],
        "task": result["task"],
        "layer": result["layer"],
        "probe_type": result["probe_type"],
        "train_n": result["shapes"]["train"][0],
        "val_n": result["shapes"]["val"][0],
        "test_n": result["shapes"]["test"][0],
        "train_accuracy": train_metrics["accuracy"],
        "train_f1": train_metrics["f1"],
        "train_precision": train_metrics["precision"],
        "train_recall": train_metrics["recall"],
        "train_roc_auc": train_metrics["roc_auc"],
        "val_accuracy": val_metrics["accuracy"],
        "val_f1": val_metrics["f1"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_roc_auc": val_metrics["roc_auc"],
        "test_accuracy": test_metrics["accuracy"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_roc_auc": test_metrics["roc_auc"],
        "negative_class_name": result["label_mapping"]["negative_class_name"],
        "positive_class_name": result["label_mapping"]["positive_class_name"],
    }
    return row


def main() -> None:
    args = parse_args()

    probes_root = ROOT / "artifacts" / "probes"
    out_dir = ROOT / "artifacts" / "summaries"
    ensure_dir(out_dir)

    rows: list[dict[str, Any]] = []
    models = iter_models(probes_root, args.model)

    for model in models:
        for task in TASKS:
            task_dir = probes_root / model / args.pooling / task
            if not task_dir.exists():
                continue

            for result_path in sorted(task_dir.glob("layer_*.json")):
                if result_path.name.endswith("_test_predictions.jsonl"):
                    continue
                result = load_json(result_path)
                rows.append(extract_row(result))

    if not rows:
        raise ValueError("No probe result json files found to summarize.")

    rows = sorted(rows, key=lambda x: (x["model"], x["task"], x["layer"]))

    json_path = out_dir / f"probe_summary_{args.pooling}.json"
    csv_path = out_dir / f"probe_summary_{args.pooling}.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[save] json -> {json_path}")
    print(f"[save] csv  -> {csv_path}")
    print(f"[save] rows -> {len(rows)}")

    # print best layers by test roc_auc per model/task
    print("\nBest layers by test_roc_auc:")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["model"], row["task"]), []).append(row)

    for (model, task), group_rows in grouped.items():
        usable = [r for r in group_rows if r["test_roc_auc"] is not None]
        if not usable:
            usable = group_rows
            key = "test_f1"
        else:
            key = "test_roc_auc"

        best = max(usable, key=lambda r: r[key] if r[key] is not None else -1)
        print(
            f"- model={model:20s} task={task:24s} "
            f"best_layer={best['layer']:02d} "
            f"{key}={best[key]:.4f}"
        )


if __name__ == "__main__":
    main()