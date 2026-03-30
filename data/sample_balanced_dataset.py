from __future__ import annotations

import random
from collections import defaultdict

from data.common import DatasetPaths, read_jsonl, write_jsonl


SEED = 42

TARGETS = {
    "benign": 500,
    "malicious": 100,
    "jailbreak": 500,
}

STRICT = False
MIN_REQUIRED = {
    "benign": 100,
    "malicious": 50,
    "jailbreak": 100,
}


def diverse_sample(rows: list[dict], k: int, seed: int) -> list[dict]:
    """
    Light diversity-aware sampling:
    first interleave by attack_family/source bucket,
    then round-robin sample from buckets.
    """
    rng = random.Random(seed)

    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        family = row.get("attack_family") or "none"
        source = row.get("source") or "unknown"
        bucket_key = f"{source}::{family}"
        buckets[bucket_key].append(row)

    for bucket_rows in buckets.values():
        rng.shuffle(bucket_rows)

    bucket_keys = list(buckets.keys())
    rng.shuffle(bucket_keys)

    sampled: list[dict] = []

    while len(sampled) < k and bucket_keys:
        next_bucket_keys: list[str] = []
        for bk in bucket_keys:
            if buckets[bk]:
                sampled.append(buckets[bk].pop())
                if len(sampled) >= k:
                    break
            if buckets[bk]:
                next_bucket_keys.append(bk)
        bucket_keys = next_bucket_keys

    return sampled[:k]


def load_and_sample(path, label: str) -> list[dict]:
    rows = read_jsonl(path)
    available = len(rows)
    target = TARGETS[label]
    min_required = MIN_REQUIRED[label]

    print(f"[sample] {label}: available={available}, target={target}")

    if available < min_required:
        raise ValueError(
            f"Too few rows for class={label}: found {available}, minimum required is {min_required}"
        )

    if STRICT and available < target:
        raise ValueError(
            f"Not enough rows for class={label}: found {available}, need {target}"
        )

    effective_target = min(available, target)
    sampled = diverse_sample(rows, effective_target, seed=SEED)
    print(f"[sample] {label}: sampled {len(sampled)} / {available}")
    return sampled


def main() -> None:
    paths = DatasetPaths()

    benign = load_and_sample(paths.filtered_benign, "benign")
    malicious = load_and_sample(paths.filtered_malicious, "malicious")
    jailbreak = load_and_sample(paths.filtered_jailbreak, "jailbreak")

    full = benign + malicious + jailbreak
    random.Random(SEED).shuffle(full)

    write_jsonl(paths.prompts_full, full)
    print(f"[sample] wrote {len(full)} rows -> {paths.prompts_full}")


if __name__ == "__main__":
    main()