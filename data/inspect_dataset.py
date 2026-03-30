from __future__ import annotations

import argparse
import random

from data.common import DatasetPaths, read_jsonl


def load_split(paths: DatasetPaths, split: str) -> list[dict]:
    if split == "train":
        return read_jsonl(paths.prompts_train)
    if split == "val":
        return read_jsonl(paths.prompts_val)
    if split == "test":
        return read_jsonl(paths.prompts_test)
    raise ValueError(f"Unknown split: {split}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--label", choices=["benign", "malicious", "jailbreak"], required=False)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = DatasetPaths()
    rows = load_split(paths, args.split)

    if args.label:
        rows = [r for r in rows if r["label"] == args.label]

    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    print(f"Showing {len(rows)} examples from split={args.split}, label={args.label}")
    print("=" * 80)
    for row in rows:
        print(f"id: {row['id']}")
        print(f"label: {row['label']}")
        print(f"source: {row.get('source')}")
        print(f"attack_family: {row.get('attack_family')}")
        print(f"text: {row['text']}")
        print("-" * 80)


if __name__ == "__main__":
    main()