from __future__ import annotations

from collections import Counter, defaultdict

from data.common import DatasetPaths, approximate_token_count, read_jsonl, write_json


def summarize_rows(rows: list[dict]) -> dict:
    by_label = Counter()
    by_source = Counter()
    by_family = Counter()

    token_counts: list[int] = []
    char_counts: list[int] = []

    for row in rows:
        by_label[row["label"]] += 1
        by_source[row.get("source", "unknown")] += 1
        by_family[row.get("attack_family") or "none"] += 1
        token_counts.append(approximate_token_count(row["text"]))
        char_counts.append(len(row["text"]))

    return {
        "num_rows": len(rows),
        "by_label": dict(by_label),
        "by_source": dict(by_source),
        "by_attack_family": dict(by_family),
        "avg_chars": round(sum(char_counts) / len(char_counts), 2) if char_counts else 0,
        "avg_tokens_approx": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
        "min_chars": min(char_counts) if char_counts else 0,
        "max_chars": max(char_counts) if char_counts else 0,
        "min_tokens_approx": min(token_counts) if token_counts else 0,
        "max_tokens_approx": max(token_counts) if token_counts else 0,
    }


def main() -> None:
    paths = DatasetPaths()

    train_rows = read_jsonl(paths.prompts_train)
    val_rows = read_jsonl(paths.prompts_val)
    test_rows = read_jsonl(paths.prompts_test)

    full_rows = train_rows + val_rows + test_rows

    summary = {
        "full": summarize_rows(full_rows),
        "train": summarize_rows(train_rows),
        "val": summarize_rows(val_rows),
        "test": summarize_rows(test_rows),
    }

    write_json(paths.dataset_summary, summary)
    print(f"[summary] wrote -> {paths.dataset_summary}")


if __name__ == "__main__":
    main()