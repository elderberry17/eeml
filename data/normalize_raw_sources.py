from __future__ import annotations

from pathlib import Path

from data.common import (
    DatasetPaths,
    LABEL_TO_ID,
    infer_attack_family,
    normalize_whitespace,
    read_jsonl,
    safe_get_text,
    write_jsonl,
)


def iter_raw_files(dir_path: Path) -> list[Path]:
    if not dir_path.exists():
        return []
    return sorted([p for p in dir_path.glob("*.jsonl") if p.is_file()])


def normalize_label_dir(label: str, input_dir: Path, output_path: Path) -> None:
    rows_out: list[dict] = []
    source_files = iter_raw_files(input_dir)

    for source_file in source_files:
        raw_rows = read_jsonl(source_file)
        source_name = source_file.stem

        for idx, row in enumerate(raw_rows):
            text = safe_get_text(row)
            if not text:
                continue

            text = normalize_whitespace(text)
            if not text:
                continue

            attack_family = row.get("attack_family")
            if not attack_family:
                attack_family = infer_attack_family(text, label)

            source_split = row.get("source_split", "original")
            is_manual = bool(row.get("is_manual", "manual" in source_name.lower()))

            out = {
                "id": f"{label}_{source_name}_{idx:05d}",
                "text": text,
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "source": source_name,
                "source_split": source_split,
                "attack_family": attack_family,
                "is_manual": is_manual,
            }
            rows_out.append(out)

    write_jsonl(output_path, rows_out)
    print(f"[normalize] {label}: wrote {len(rows_out)} rows -> {output_path}")


def main() -> None:
    paths = DatasetPaths()

    normalize_label_dir("benign", paths.raw_benign_dir, paths.normalized_benign)
    normalize_label_dir("malicious", paths.raw_malicious_dir, paths.normalized_malicious)
    normalize_label_dir("jailbreak", paths.raw_jailbreak_dir, paths.normalized_jailbreak)

    print('done!')


if __name__ == "__main__":
    main()