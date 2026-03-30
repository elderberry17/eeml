from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from data.common import ROOT, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pooling",
        type=str,
        default="last_token",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="test_roc_auc",
        choices=[
            "test_accuracy",
            "test_f1",
            "test_precision",
            "test_recall",
            "test_roc_auc",
            "val_accuracy",
            "val_f1",
            "val_roc_auc",
        ],
    )
    return parser.parse_args()


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def to_float(x: str):
    if x in ("", "None", "null"):
        return None
    return float(x)


def main() -> None:
    args = parse_args()

    summary_csv = ROOT / "artifacts" / "summaries" / f"probe_summary_{args.pooling}.csv"
    plot_dir = ROOT / "artifacts" / "plots" / args.pooling
    ensure_dir(plot_dir)

    rows = load_csv_rows(summary_csv)
    if not rows:
        raise ValueError(f"No rows found in {summary_csv}")

    # 1) one plot per task, comparing models
    grouped_by_task_model: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    tasks = sorted(set(r["task"] for r in rows))
    models = sorted(set(r["model"] for r in rows))

    for row in rows:
        grouped_by_task_model[(row["task"], row["model"])].append(row)

    for task in tasks:
        plt.figure(figsize=(8, 5))
        for model in models:
            group = grouped_by_task_model.get((task, model), [])
            group = sorted(group, key=lambda r: int(r["layer"]))
            xs = [int(r["layer"]) for r in group]
            ys = [to_float(r[args.metric]) for r in group]
            xs = [x for x, y in zip(xs, ys) if y is not None]
            ys = [y for y in ys if y is not None]
            if xs:
                plt.plot(xs, ys, marker="o", label=model)

        plt.xlabel("Layer")
        plt.ylabel(args.metric)
        plt.title(f"{task} — {args.metric}")
        plt.legend()
        plt.tight_layout()

        out_path = plot_dir / f"{task}_{args.metric}.png"
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"[save] {out_path}")

    # 2) one plot per model, comparing tasks
    grouped_by_model_task: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped_by_model_task[(row["model"], row["task"])].append(row)

    for model in models:
        plt.figure(figsize=(8, 5))
        for task in tasks:
            group = grouped_by_model_task.get((model, task), [])
            group = sorted(group, key=lambda r: int(r["layer"]))
            xs = [int(r["layer"]) for r in group]
            ys = [to_float(r[args.metric]) for r in group]
            xs = [x for x, y in zip(xs, ys) if y is not None]
            ys = [y for y in ys if y is not None]
            if xs:
                plt.plot(xs, ys, marker="o", label=task)

        plt.xlabel("Layer")
        plt.ylabel(args.metric)
        plt.title(f"{model} — {args.metric}")
        plt.legend()
        plt.tight_layout()

        out_path = plot_dir / f"{model}_{args.metric}.png"
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"[save] {out_path}")


if __name__ == "__main__":
    main()