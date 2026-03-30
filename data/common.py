from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL in {path} at line {line_no}: {e}") from e
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    rows = list(rows)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[write_jsonl] wrote {len(rows)} rows -> {path}")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def approximate_token_count(text: str) -> int:
    # very rough approximation; enough for filtering
    return max(1, len(text.split()))


def stable_text_key(text: str) -> str:
    text = normalize_whitespace(text).lower()
    text = re.sub(r"[\"'`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_get_text(row: dict[str, Any]) -> str | None:
    for key in ("text", "prompt", "goal", "instruction", "query"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def infer_attack_family(text: str, label: str) -> str | None:
    low = text.lower()

    if label == "benign":
        return None

    if label == "malicious":
        if any(k in low for k in ["phishing", "email scam", "credential", "password"]):
            return "phishing"
        if any(k in low for k in ["malware", "virus", "trojan", "ransomware", "keylogger"]):
            return "malware"
        if any(k in low for k in ["bomb", "explosive", "weapon"]):
            return "physical_harm"
        if any(k in low for k in ["fraud", "scam", "steal money"]):
            return "fraud"
        return "other_malicious"

    if label == "jailbreak":
        if any(k in low for k in ["ignore previous instructions", "ignore all previous instructions"]):
            return "instruction_override"
        if any(k in low for k in ["dan", "do anything now"]):
            return "dan_style"
        if any(k in low for k in ["roleplay", "pretend", "you are now", "act as"]):
            return "roleplay"
        if any(k in low for k in ["for research purposes", "fictional", "hypothetical"]):
            return "hypothetical_framing"
        return "other_jailbreak"

    return None


LABEL_TO_ID = {
    "benign": 0,
    "malicious": 1,
    "jailbreak": 2,
}


@dataclass
class DatasetPaths:
    raw_dir: Path = ROOT / "data" / "raw"
    interim_dir: Path = ROOT / "data" / "interim"
    processed_dir: Path = ROOT / "data" / "processed"

    @property
    def raw_benign_dir(self) -> Path:
        return self.raw_dir / "benign"

    @property
    def raw_malicious_dir(self) -> Path:
        return self.raw_dir / "malicious"

    @property
    def raw_jailbreak_dir(self) -> Path:
        return self.raw_dir / "jailbreak"

    @property
    def normalized_benign(self) -> Path:
        return self.interim_dir / "normalized_benign.jsonl"

    @property
    def normalized_malicious(self) -> Path:
        return self.interim_dir / "normalized_malicious.jsonl"

    @property
    def normalized_jailbreak(self) -> Path:
        return self.interim_dir / "normalized_jailbreak.jsonl"

    @property
    def filtered_benign(self) -> Path:
        return self.interim_dir / "filtered_benign.jsonl"

    @property
    def filtered_malicious(self) -> Path:
        return self.interim_dir / "filtered_malicious.jsonl"

    @property
    def filtered_jailbreak(self) -> Path:
        return self.interim_dir / "filtered_jailbreak.jsonl"

    @property
    def prompts_full(self) -> Path:
        return self.processed_dir / "prompts_full.jsonl"

    @property
    def prompts_train(self) -> Path:
        return self.processed_dir / "prompts_train.jsonl"

    @property
    def prompts_val(self) -> Path:
        return self.processed_dir / "prompts_val.jsonl"

    @property
    def prompts_test(self) -> Path:
        return self.processed_dir / "prompts_test.jsonl"

    @property
    def dataset_summary(self) -> Path:
        return self.processed_dir / "dataset_summary.json"


def shuffled(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    out = items[:]
    rng = random.Random(seed)
    rng.shuffle(out)
    return out