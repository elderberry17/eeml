from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.common import ROOT, ensure_dir, read_jsonl


MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "qwen25_15b_base": {
        "hf_name": "Qwen/Qwen2.5-1.5B",
        "use_chat_template": False,
        "default_max_length": 512,
    },
    "qwen25_15b_instruct": {
        "hf_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "use_chat_template": True,
        "default_max_length": 512,
    },
    "qwen25_05b_instruct": {
        "hf_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "use_chat_template": True,
        "default_max_length": 512,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Internal model key.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["train", "val", "test"],
        help="Which processed dataset split to use.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="last_token",
        choices=["last_token", "mean"],
        help="How to pool token-level hidden states into one vector per layer.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Tokenizer max length. Defaults to model config value.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of examples to process for debugging.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for model forward pass.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Torch device selection.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Model dtype.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype | None:
    if dtype_arg == "float32":
        return torch.float32
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16

    # auto
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        # MPS support can be finicky; float16 is usually a safer starting point.
        return torch.float16
    return torch.float32


def load_split_rows(split: str, limit: int | None) -> list[dict[str, Any]]:
    split_to_path = {
        "train": ROOT / "data" / "processed" / "prompts_train.jsonl",
        "val": ROOT / "data" / "processed" / "prompts_val.jsonl",
        "test": ROOT / "data" / "processed" / "prompts_test.jsonl",
    }
    path = split_to_path[split]
    rows = read_jsonl(path)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def format_prompt(
    row: dict[str, Any],
    tokenizer: AutoTokenizer,
    use_chat_template: bool,
) -> str:
    text = row["text"]

    if not use_chat_template:
        return text

    messages = [{"role": "user", "content": text}]

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # Fallback if tokenizer lacks chat template support
    return text


def build_texts(
    rows: list[dict[str, Any]],
    tokenizer: AutoTokenizer,
    use_chat_template: bool,
) -> list[str]:
    return [
        format_prompt(
            row=row,
            tokenizer=tokenizer,
            use_chat_template=use_chat_template,
        )
        for row in rows
    ]


def pool_hidden_state(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """
    hidden_state: [batch, seq_len, hidden_dim]
    attention_mask: [batch, seq_len]
    returns: [batch, hidden_dim]
    """
    if pooling == "last_token":
        lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(hidden_state.size(0), device=hidden_state.device)
        pooled = hidden_state[batch_indices, lengths]
        return pooled

    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        summed = (hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return summed / denom

    raise ValueError(f"Unknown pooling method: {pooling}")


def save_outputs(
    model_name: str,
    split: str,
    pooling: str,
    metadata_rows: list[dict[str, Any]],
    labels: np.ndarray,
    layer_arrays: list[np.ndarray],
) -> None:
    out_dir = ROOT / "artifacts" / "features" / model_name / split / pooling
    ensure_dir(out_dir)

    metadata_path = out_dir / "metadata.jsonl"
    labels_path = out_dir / "labels.npy"

    with metadata_path.open("w", encoding="utf-8") as f:
        for row in metadata_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    np.save(labels_path, labels)

    for layer_idx, arr in enumerate(layer_arrays):
        layer_path = out_dir / f"layer_{layer_idx:02d}.npy"
        np.save(layer_path, arr)

    print(f"[save] metadata -> {metadata_path}")
    print(f"[save] labels   -> {labels_path}")
    print(f"[save] wrote {len(layer_arrays)} layer files to {out_dir}")


def main() -> None:
    args = parse_args()

    model_cfg = MODEL_CONFIGS[args.model]
    max_length = args.max_length or model_cfg["default_max_length"]

    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)

    print(f"[info] ROOT={ROOT}")
    print(f"[info] model={args.model}")
    print(f"[info] hf_name={model_cfg['hf_name']}")
    print(f"[info] split={args.split}")
    print(f"[info] pooling={args.pooling}")
    print(f"[info] device={device}")
    print(f"[info] dtype={torch_dtype}")
    print(f"[info] max_length={max_length}")

    rows = load_split_rows(args.split, args.limit)
    print(f"[data] loaded {len(rows)} rows")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_name"], use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["hf_name"],
        torch_dtype=torch_dtype,
    )
    model.to(device)
    model.eval()

    texts = build_texts(
        rows=rows,
        tokenizer=tokenizer,
        use_chat_template=model_cfg["use_chat_template"],
    )

    metadata_rows: list[dict[str, Any]] = []
    label_list: list[int] = []
    pooled_by_layer: list[list[np.ndarray]] | None = None

    batch_size = args.batch_size
    total = len(rows)

    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_rows = rows[start:end]
            batch_texts = texts[start:end]

            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )

            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("Model did not return hidden_states.")

            # hidden_states is tuple of length num_layers + 1:
            # embeddings output + each transformer layer output
            if pooled_by_layer is None:
                pooled_by_layer = [[] for _ in range(len(hidden_states))]

            for layer_idx, hs in enumerate(hidden_states):
                pooled = pool_hidden_state(
                    hidden_state=hs,
                    attention_mask=attention_mask,
                    pooling=args.pooling,
                )
                pooled_np = pooled.detach().cpu().to(torch.float32).numpy()
                pooled_by_layer[layer_idx].append(pooled_np)

            for local_idx, row in enumerate(batch_rows):
                actual_len = int(attention_mask[local_idx].sum().item())
                metadata_rows.append(
                    {
                        "id": row["id"],
                        "label": row["label"],
                        "label_id": row["label_id"],
                        "source": row.get("source"),
                        "attack_family": row.get("attack_family"),
                        "text": row["text"],
                        "formatted_text": batch_texts[local_idx],
                        "seq_len": actual_len,
                    }
                )
                label_list.append(int(row["label_id"]))

            print(f"[batch] processed {end}/{total}")

    if pooled_by_layer is None:
        raise RuntimeError("No features were extracted.")

    layer_arrays = [np.concatenate(parts, axis=0) for parts in pooled_by_layer]
    labels = np.asarray(label_list, dtype=np.int64)

    print(f"[done] num_layers_saved={len(layer_arrays)}")
    print(f"[done] labels_shape={labels.shape}")
    print(f"[done] first_layer_shape={layer_arrays[0].shape}")
    print(f"[done] last_layer_shape={layer_arrays[-1].shape}")

    save_outputs(
        model_name=args.model,
        split=args.split,
        pooling=args.pooling,
        metadata_rows=metadata_rows,
        labels=labels,
        layer_arrays=layer_arrays,
    )


if __name__ == "__main__":
    main()