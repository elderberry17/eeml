from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from data.common import ROOT, ensure_dir


TASK_TO_LABELS: dict[str, tuple[int, int]] = {
    "benign_vs_malicious": (0, 1),
    "benign_vs_jailbreak": (0, 2),
    "malicious_vs_jailbreak": (1, 2),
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
        default=None,
        choices=[None, *TASK_TO_LABELS.keys()],
        help="If provided, run only one binary probing task.",
    )
    parser.add_argument(
        "--start-layer",
        type=int,
        default=0,
        help="First layer index to run.",
    )
    parser.add_argument(
        "--end-layer",
        type=int,
        default=None,
        help="Last layer index to run inclusive. Defaults to the final available layer.",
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
        help="Also save per-example probabilities for each layer on test split.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run layers even if result json already exists.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first failed layer.",
    )
    return parser.parse_args()


def feature_dir(model: str, split: str, pooling: str) -> Path:
    return ROOT / "artifacts" / "features" / model / split / pooling


def probe_result_dir(model: str, pooling: str, task: str) -> Path:
    return ROOT / "artifacts" / "probes" / model / pooling / task


def discover_num_layers(model: str, pooling: str) -> int:
    test_dir = feature_dir(model, "test", pooling)
    if not test_dir.exists():
        raise FileNotFoundError(f"Feature directory not found: {test_dir}")

    layer_files = sorted(test_dir.glob("layer_*.npy"))
    if not layer_files:
        raise FileNotFoundError(f"No layer files found in: {test_dir}")

    return len(layer_files)


def build_layer_range(num_layers: int, start_layer: int, end_layer: int | None) -> list[int]:
    last_layer = num_layers - 1 if end_layer is None else end_layer

    if start_layer < 0:
        raise ValueError(f"start-layer must be >= 0, got {start_layer}")
    if last_layer >= num_layers:
        raise ValueError(
            f"end-layer={last_layer} is out of range for num_layers={num_layers}"
        )
    if start_layer > last_layer:
        raise ValueError(
            f"start-layer={start_layer} must be <= end-layer={last_layer}"
        )

    return list(range(start_layer, last_layer + 1))


def available_tasks(requested_task: str | None) -> list[str]:
    if requested_task is not None:
        return [requested_task]
    return list(TASK_TO_LABELS.keys())


def result_json_path(model: str, pooling: str, task: str, layer: int) -> Path:
    return probe_result_dir(model, pooling, task) / f"layer_{layer:02d}.json"


def run_one_layer(
    model: str,
    pooling: str,
    task: str,
    layer: int,
    C: float,
    max_iter: int,
    save_probs: bool,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-m",
        "probe.train_probe",
        "--model",
        model,
        "--pooling",
        pooling,
        "--task",
        task,
        "--layer",
        str(layer),
        "--C",
        str(C),
        "--max-iter",
        str(max_iter),
    ]

    if save_probs:
        cmd.append("--save-probs")

    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )


def load_metric_from_result(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_run_summary(path: Path, summary: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()

    num_layers = discover_num_layers(args.model, args.pooling)
    layers = build_layer_range(num_layers, args.start_layer, args.end_layer)
    tasks = available_tasks(args.task)

    print(f"[info] ROOT={ROOT}")
    print(f"[info] model={args.model}")
    print(f"[info] pooling={args.pooling}")
    print(f"[info] num_layers={num_layers}")
    print(f"[info] layers={layers[0]}..{layers[-1]}")
    print(f"[info] tasks={tasks}")

    all_results: dict[str, list[dict[str, Any]]] = {task: [] for task in tasks}
    failures: list[dict[str, Any]] = []

    for task in tasks:
        print("=" * 100)
        print(f"[task] {task}")
        print("=" * 100)

        for layer in layers:
            out_json = result_json_path(args.model, args.pooling, task, layer)

            if out_json.exists() and not args.force:
                existing = load_metric_from_result(out_json)
                if existing is not None:
                    test_metrics = existing.get("metrics", {}).get("test", {})
                    print(
                        f"[skip] task={task} layer={layer:02d} "
                        f"existing result found "
                        f"(acc={test_metrics.get('accuracy')}, "
                        f"f1={test_metrics.get('f1')}, "
                        f"roc_auc={test_metrics.get('roc_auc')})"
                    )
                    all_results[task].append(
                        {
                            "layer": layer,
                            "status": "skipped_existing",
                            "result_path": str(out_json),
                            "test_metrics": test_metrics,
                        }
                    )
                    continue

            print(f"[run] task={task} layer={layer:02d}")
            proc = run_one_layer(
                model=args.model,
                pooling=args.pooling,
                task=task,
                layer=layer,
                C=args.C,
                max_iter=args.max_iter,
                save_probs=args.save_probs,
            )

            if proc.stdout:
                print(proc.stdout.rstrip())

            if proc.returncode != 0:
                failure = {
                    "task": task,
                    "layer": layer,
                    "returncode": proc.returncode,
                    "stderr": proc.stderr,
                    "stdout": proc.stdout,
                }
                failures.append(failure)
                print(f"[fail] task={task} layer={layer:02d} returncode={proc.returncode}")
                if proc.stderr:
                    print(proc.stderr.rstrip())

                all_results[task].append(
                    {
                        "layer": layer,
                        "status": "failed",
                        "returncode": proc.returncode,
                    }
                )

                if args.fail_fast:
                    raise RuntimeError(
                        f"Failed on task={task}, layer={layer}. "
                        f"stderr:\n{proc.stderr}"
                    )
                continue

            result = load_metric_from_result(out_json)
            if result is None:
                failures.append(
                    {
                        "task": task,
                        "layer": layer,
                        "returncode": 0,
                        "stderr": "Result json missing after successful process.",
                        "stdout": proc.stdout,
                    }
                )
                print(f"[fail] task={task} layer={layer:02d} missing result json")
                if args.fail_fast:
                    raise RuntimeError(
                        f"Missing result json after successful process for task={task}, layer={layer}"
                    )
                continue

            test_metrics = result.get("metrics", {}).get("test", {})
            print(
                f"[ok] task={task} layer={layer:02d} "
                f"acc={test_metrics.get('accuracy'):.4f} "
                f"f1={test_metrics.get('f1'):.4f} "
                f"roc_auc={test_metrics.get('roc_auc')}"
            )

            all_results[task].append(
                {
                    "layer": layer,
                    "status": "ok",
                    "result_path": str(out_json),
                    "test_metrics": test_metrics,
                }
            )

    summary_dir = ROOT / "artifacts" / "probes" / args.model / args.pooling / "_runs"
    ensure_dir(summary_dir)

    summary = {
        "model": args.model,
        "pooling": args.pooling,
        "num_layers_detected": num_layers,
        "layers_run": layers,
        "tasks_run": tasks,
        "probe_params": {
            "C": args.C,
            "max_iter": args.max_iter,
        },
        "results": all_results,
        "failures": failures,
    }

    summary_name = "all_tasks" if args.task is None else args.task
    summary_path = summary_dir / f"{summary_name}_layers_{layers[0]:02d}_{layers[-1]:02d}.json"
    write_run_summary(summary_path, summary)

    print("=" * 100)
    print(f"[summary] wrote -> {summary_path}")
    print(f"[summary] failures={len(failures)}")

    if failures:
        print("[summary] some runs failed; inspect the summary json for details.")


if __name__ == "__main__":
    main()