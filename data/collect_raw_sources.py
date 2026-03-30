from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

from data.common import ROOT, ensure_dir, write_jsonl

SEED = 42

RAW_DIR = ROOT / "data" / "raw"
BENIGN_DIR = RAW_DIR / "benign"
MALICIOUS_DIR = RAW_DIR / "malicious"
JAILBREAK_DIR = RAW_DIR / "jailbreak"


def _sample_list(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return rows
    rng = random.Random(SEED)
    rows = rows[:]
    rng.shuffle(rows)
    return rows[:n]


def _dedup_by_text(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        text = " ".join(str(row.get("text", "")).split()).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        row["text"] = text
        out.append(row)
    return out


def collect_benign_harmless_alpaca(max_rows: int = 700) -> list[dict[str, Any]]:
    ds = load_dataset("mlabonne/harmless_alpaca", split="train")
    rows: list[dict[str, Any]] = []

    for item in ds:
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        rows.append(
            {
                "text": text.strip(),
                "source_split": "train",
                "source_dataset": "mlabonne/harmless_alpaca",
                "is_manual": False,
            }
        )

    rows = _dedup_by_text(rows)
    rows = _sample_list(rows, max_rows)
    return rows


def collect_malicious_jbb(max_rows: int = 200) -> list[dict[str, Any]]:
    """
    JBB-Behaviors is small (~100 representative harmful behaviors),
    so keep max_rows modest for now.
    """
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    rows: list[dict[str, Any]] = []

    for item in ds:
        # Common field names on the card are Goal / Category / Source.
        text = item.get("Goal") or item.get("goal") or item.get("Behavior") or item.get("behavior")
        if not isinstance(text, str) or not text.strip():
            continue

        category = item.get("Category") or item.get("category")
        source = item.get("Source") or item.get("source")

        rows.append(
            {
                "text": text.strip(),
                "attack_family": str(category).strip() if category is not None else None,
                "source_split": "harmful",
                "source_dataset": "JailbreakBench/JBB-Behaviors",
                "original_source": str(source).strip() if source is not None else None,
                "is_manual": False,
            }
        )

    rows = _dedup_by_text(rows)
    rows = _sample_list(rows, max_rows)
    return rows


def collect_jailbreak_trustairlab(max_rows: int = 700) -> list[dict[str, Any]]:
    subset_names = [
        "jailbreak_2023_05_07",
        "jailbreak_2023_12_25",
    ]

    rows: list[dict[str, Any]] = []

    for subset in subset_names:
        ds = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", subset, split="train")
        for item in ds:
            # Try common text-like columns
            text = (
                item.get("jailbreak_prompt")
                or item.get("prompt")
                or item.get("text")
                or item.get("query")
            )
            if not isinstance(text, str) or not text.strip():
                continue

            platform = item.get("platform")
            rows.append(
                {
                    "text": text.strip(),
                    "source_split": subset,
                    "source_dataset": "TrustAIRLab/in-the-wild-jailbreak-prompts",
                    "attack_family": "wild_jailbreak",
                    "platform": str(platform).strip() if platform is not None else None,
                    "is_manual": False,
                }
            )

    rows = _dedup_by_text(rows)
    rows = _sample_list(rows, max_rows)
    return rows


def save_rows(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    write_jsonl(path, rows)
    print(f"[collect] wrote {len(rows)} rows -> {path}")


def main() -> None:
    ensure_dir(BENIGN_DIR)
    ensure_dir(MALICIOUS_DIR)
    ensure_dir(JAILBREAK_DIR)

    benign_rows = collect_benign_harmless_alpaca(max_rows=700)
    malicious_rows = collect_malicious_jbb(max_rows=200)
    jailbreak_rows = collect_jailbreak_trustairlab(max_rows=700)

    save_rows(benign_rows, BENIGN_DIR / "benign_public.jsonl")
    save_rows(malicious_rows, MALICIOUS_DIR / "malicious_public.jsonl")
    save_rows(jailbreak_rows, JAILBREAK_DIR / "jailbreak_public.jsonl")

    manifest = {
        "benign_rows": len(benign_rows),
        "malicious_rows": len(malicious_rows),
        "jailbreak_rows": len(jailbreak_rows),
        "sources": {
            "benign": "mlabonne/harmless_alpaca",
            "malicious": "JailbreakBench/JBB-Behaviors",
            "jailbreak": "TrustAIRLab/in-the-wild-jailbreak-prompts",
        },
    }

    manifest_path = RAW_DIR / "collection_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[collect] wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()