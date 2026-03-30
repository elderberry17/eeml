from __future__ import annotations

import random
from collections import defaultdict

from data.common import DatasetPaths, read_jsonl, write_jsonl


SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def stratified_split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    rng = random.Random(SEED)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for label, items in by_label.items():
        rng.shuffle(items)

        n = len(items)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        n_test = n - n_train - n_val

        train_part = items[:n_train]
        val_part = items[n_train:n_train + n_val]
        test_part = items[n_train + n_val:]

        for row in train_part:
            row["split"] = "train"
        for row in val_part:
            row["split"] = "val"
        for row in test_part:
            row["split"] = "test"

        train_rows.extend(train_part)
        val_rows.extend(val_part)
        test_rows.extend(test_part)

        print(
            f"[split] {label}: train={len(train_part)} val={len(val_part)} test={len(test_part)}"
        )

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    return train_rows, val_rows, test_rows


def main() -> None:
    paths = DatasetPaths()
    rows = read_jsonl(paths.prompts_full)

    train_rows, val_rows, test_rows = stratified_split(rows)

    write_jsonl(paths.prompts_train, train_rows)
    write_jsonl(paths.prompts_val, val_rows)
    write_jsonl(paths.prompts_test, test_rows)

    print(f"[split] wrote train -> {paths.prompts_train}")
    print(f"[split] wrote val   -> {paths.prompts_val}")
    print(f"[split] wrote test  -> {paths.prompts_test}")


if __name__ == "__main__":
    main()