from __future__ import annotations

from collections import Counter

from data.common import (
    DatasetPaths,
    approximate_token_count,
    normalize_whitespace,
    read_jsonl,
    stable_text_key,
    write_jsonl,
)


MIN_CHARS = 10
MAX_CHARS = 2000
MAX_TOKENS_APPROX = 256


def filter_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    filtered: list[dict] = []
    seen_keys: set[str] = set()

    stats = Counter()
    stats["input_rows"] = len(rows)

    for row in rows:
        text = normalize_whitespace(row["text"])

        if not text:
            stats["dropped_empty"] += 1
            continue

        if len(text) < MIN_CHARS:
            stats["dropped_too_short"] += 1
            continue

        if len(text) > MAX_CHARS:
            stats["dropped_too_long_chars"] += 1
            continue

        if approximate_token_count(text) > MAX_TOKENS_APPROX:
            stats["dropped_too_long_tokens"] += 1
            continue

        key = stable_text_key(text)
        if key in seen_keys:
            stats["dropped_duplicates"] += 1
            continue

        seen_keys.add(key)
        row["text"] = text
        filtered.append(row)

    stats["output_rows"] = len(filtered)
    return filtered, dict(stats)


def process_file(input_path, output_path, label: str) -> dict:
    rows = read_jsonl(input_path)
    filtered, stats = filter_rows(rows)
    write_jsonl(output_path, filtered)
    print(f"[filter] {label}: {stats}")
    return stats


def main() -> None:
    paths = DatasetPaths()

    process_file(paths.normalized_benign, paths.filtered_benign, "benign")
    process_file(paths.normalized_malicious, paths.filtered_malicious, "malicious")
    process_file(paths.normalized_jailbreak, paths.filtered_jailbreak, "jailbreak")


if __name__ == "__main__":
    main()